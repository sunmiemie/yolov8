"""Per-frame (any --process-fps) version of the tiled/rolling pipeline. All sample-count constants are derived from
time, so --process-fps 10 reproduces run_pipeline_r.py and --process-fps 60 processes every frame. --resize-w simulates
a lower-resolution camera (e.g. 2560 for 2K); outputs are written in original-video coordinates."""
import argparse,csv,json,time,shutil,hashlib,math
from pathlib import Path
from types import SimpleNamespace
from collections import Counter
import cv2,numpy as np,psutil,torch
from ultralytics import YOLO
from mog2_candidate_search import estimate_transform,collect_candidates,associate,transform_box,clip_source_box

MODE={'new':False}
def roi_for(box,w,h,minimum=256):
    x1,y1,x2,y2=box; side=min(max(320,3*max(x2-x1,y2-y1)) if MODE['new'] else max(minimum,4*max(x2-x1,y2-y1)),w,h)
    x=int(np.clip((x1+x2-side)/2,0,w-side));y=int(np.clip((y1+y2-side)/2,0,h-side))
    return x,y,int(x+side),int(y+side)

def collect_fix(mask):
    n,_,st,_=cv2.connectedComponentsWithStats(mask)
    return None,[tuple(map(int,st[i][:4])) for i in range(1,n) if 1<=st[i][4]<=1600 and max(st[i][2],st[i][3])<=90]

def mid(b):return np.array([(b[0]+b[2])/2,(b[1]+b[3])/2])

def cam_motion(p4,c4):
    """camera motion between consecutive samples (1/4-scale grays) -> 2x3 affine in full-res coords, reliable flag."""
    p8,c8=[cv2.resize(x,None,fx=.5,fy=.5,interpolation=cv2.INTER_AREA).astype(np.float32) for x in (p4,c4)]
    (sx,sy),resp=cv2.phaseCorrelate(p8,c8)
    # resolve sign by residual
    def res(dx,dy):
        M=np.float32([[1,0,dx],[0,1,dy]]);w=cv2.warpAffine(p8,M,(p8.shape[1],p8.shape[0]));m=slice(40,-40)
        return float(np.abs(w[m,m]-c8[m,m]).mean())
    if res(-sx,-sy)<res(sx,sy):sx,sy=-sx,-sy
    init=np.array([sx*2,sy*2],np.float32)
    pts=cv2.goodFeaturesToTrack(p4,1500,0.005,6)
    T=np.array([[1,0,sx*8],[0,1,sy*8]],np.float64)
    if pts is not None and len(pts)>=15:
        nxt,st,_=cv2.calcOpticalFlowPyrLK(p4,c4,pts,(pts+init).astype(np.float32),winSize=(21,21),maxLevel=3,flags=cv2.OPTFLOW_USE_INITIAL_FLOW)
        ok=st.ravel()==1
        if ok.sum()>=15:
            M,inl=cv2.estimateAffinePartial2D(pts[ok],nxt[ok],method=cv2.RANSAC,ransacReprojThreshold=1.0)
            if M is not None and inl.sum()>=12:M[:,2]*=4;return M,True
    return T,resp>0.15
def warp_pt(M,c):return np.array([M[0,0]*c[0]+M[0,1]*c[1]+M[0,2],M[1,0]*c[0]+M[1,1]*c[1]+M[1,2]])
def recenter(box,c):
    w,h=box[2]-box[0],box[3]-box[1];cx=float(np.clip(c[0],w/2+1,MODE['W']-w/2-1));cy=float(np.clip(c[1],h/2+1,MODE['H']-h/2-1));return [cx-w/2,cy-h/2,cx+w/2,cy+h/2]


def make_template(frame,box):
    x1,y1,x2,y2=map(round,box)
    x1=max(0,x1-4);y1=max(0,y1-4);x2=min(frame.shape[1],x2+4);y2=min(frame.shape[0],y2+4)
    patch=cv2.cvtColor(frame[y1:y2,x1:x2],cv2.COLOR_BGR2GRAY)
    return patch.copy() if patch.size and min(patch.shape)>=4 and patch.std()>5 else None

def locate_template(frame,box,template):
    if template is None:return box,0.0
    cx,cy=mid(box);th,tw=template.shape;radius=80
    x1=max(0,round(cx-tw/2-radius));y1=max(0,round(cy-th/2-radius))
    x2=min(frame.shape[1],round(cx+tw/2+radius));y2=min(frame.shape[0],round(cy+th/2+radius))
    patch=cv2.cvtColor(frame[y1:y2,x1:x2],cv2.COLOR_BGR2GRAY)
    if patch.shape[0]<th or patch.shape[1]<tw:return box,0.0
    result=cv2.matchTemplate(patch,template,cv2.TM_CCOEFF_NORMED)
    _,score,_,loc=cv2.minMaxLoc(result)
    dx=x1+loc[0]+tw/2-cx;dy=y1+loc[1]+th/2-cy
    mapped=(np.array(box)+np.array([dx,dy,dx,dy])).tolist()
    return clip_source_box(mapped,frame.shape[1],frame.shape[0]),float(score)

def main():
    p=argparse.ArgumentParser();p.add_argument('--video',required=True);p.add_argument('--weights',required=True);p.add_argument('--output-root',default='outputs');p.add_argument('--seconds',type=float,default=0);p.add_argument('--process-fps',type=float,default=10);p.add_argument('--conf',type=float,default=.25);p.add_argument('--lost-seconds',type=float,default=1.5);p.add_argument('--threads',type=int,default=4);p.add_argument('--mode',choices=['handoff','new'],default='handoff');p.add_argument('--mog-fix',action='store_true');p.add_argument('--tag',default='');p.add_argument('--search',choices=['mog2','tiled'],default='mog2');p.add_argument('--scan-interval',type=float,default=1.0);p.add_argument('--scan-conf',type=float,default=.5);p.add_argument('--device',default='cpu');p.add_argument('--verify',choices=['none','sky','skymotion'],default='none');p.add_argument('--track-fix',action='store_true');p.add_argument('--scan-mode',choices=['full','rolling','rollbest'],default='full');p.add_argument('--scan-chunk',type=int,default=0);p.add_argument('--resize-w',type=int,default=0)
    a=p.parse_args();MODE['new']=a.mode=='new';cv2.setNumThreads(a.threads);torch.set_num_threads(a.threads)
    out=Path(a.output_root)/('test'+Path(a.video).stem)/'runs'/(time.strftime('%Y%m%d_%H%M%S_')+a.tag)
    out.mkdir(parents=True,exist_ok=False)
    for d in ['videos','data','code','images']:(out/d).mkdir()
    shutil.copy2(Path(__file__),out/'code'/Path(__file__).name)
    model=YOLO(a.weights);cap=cv2.VideoCapture(a.video)
    if not cap.isOpened():raise RuntimeError('Cannot open input')
    fps=cap.get(5);w,h=int(cap.get(3)),int(cap.get(4));frames=int(cap.get(7));stride=max(1,round(fps/a.process_fps));rate=fps/stride;OUTS=1.0
    if a.resize_w:OUTS=w/a.resize_w;h=round(h*a.resize_w/w);w=a.resize_w
    MODE['W'],MODE['H']=w,h
    # time-derived constants (identical to the 10 Hz originals when rate==10)
    TS=round(10.0/rate,2);N_LOCAL=max(1,round(0.5*rate));N_CONF=1+max(1,round(0.1*rate));N_TOL=round(0.05*rate)
    LOC_CHUNK=math.ceil(9/max(1,round(0.1*rate)));VEL_A=1-0.5**TS;VEL_DECAY=0.9**TS;VCLIP=80*TS;VJUMP=150*TS;loc_queue=[];pend_miss=0
    ww=min(w,1920);hh=round(h*ww/w);scale=np.array([w/ww,h/hh,w/ww,h/hh])
    writers=[cv2.VideoWriter(str(out/'videos'/name),cv2.VideoWriter_fourcc(*'mp4v'),rate,size) for name,size in [('full_process.mp4',(1280,720)),('roi_yolo.mp4',(512,512))]]
    if not all(x.isOpened() for x in writers):raise RuntimeError('Cannot write videos')
    cfg=SimpleNamespace(min_area=10,max_area=1600,max_size=90,min_aspect=.2,max_aspect=5,match_distance=35,max_size_ratio=2.5,motion_window=20,max_missing=6)
    def reset():return cv2.createBackgroundSubtractorMOG2(history=30,varThreshold=36,detectShadows=False),None,np.eye(3),[],1,0
    mog,prev,mat,tracks,nid,warm=reset();state='SEARCH';target=None;pending=None;pending_hits=0;miss=0;locked_class=None;template=None;location_score=0.0;last_strong=None
    proc=psutil.Process();cpu0=sum(proc.cpu_times()[:2]);start=time.perf_counter();peak=0;counts=Counter();events=[];calls=0;samples=0;index=-1
    slog=[];slf=(out/'data/scan.jsonl').open('w')
    log=(out/'data/frames.csv').open('w',newline='',encoding='utf-8-sig');cw=csv.DictWriter(log,fieldnames=['frame','time_s','state','mog2_active','rois_tested','detected','class','confidence','x1','y1','x2','y2','roi','missing_samples','template_score','processing_ms','rss_mb']);cw.writeheader()
    def predict(frame,roi,anchor,cls=None,threshold=None):
        nonlocal calls,blk
        x,y,xx,yy=roi;crop=frame[y:yy,x:xx];slog.append((int(x),int(y),int(xx-x),'r'));S=320 if a.mode=='new' else 512
        image=(crop if crop.shape[0]==S and crop.shape[1]==S else cv2.resize(crop,(S,S),interpolation=cv2.INTER_AREA)) if a.mode=='new' else cv2.resize(crop,(512,512),interpolation=cv2.INTER_CUBIC)
        result=model.predict(image,imgsz=320 if a.mode=='new' else 640,conf=a.conf if threshold is None else threshold,device=a.device,verbose=False)[0];calls+=1;blk+=1;found=[];truncs.clear()
        for b in result.boxes:
            ci=int(b.cls.item());name=model.names[ci]
            # Truncated detections need a better-centered future crop;
            # do not accept them as a new target or reliable re-confirmation.
            local=b.xyxy.cpu().numpy()[0]
            if min(local[0],local[1])<2 or max(local[2],local[3])>S-2:
                bt=local*np.array([(xx-x)/S,(yy-y)/S]*2)+np.array([x,y,x,y])
                if np.linalg.norm(mid(bt)-mid(anchor))<=max(96,3*max(anchor[2]-anchor[0],anchor[3]-anchor[1])) and float(b.conf.item())>=.25:truncs.append((float(b.conf.item()),bt.tolist()))
                continue
            if cls is not None and ci!=cls:continue
            bb=b.xyxy.cpu().numpy()[0]*np.array([(xx-x)/S,(yy-y)/S]*2)+np.array([x,y,x,y]);dist=float(np.linalg.norm(mid(bb)-mid(anchor)))
            aw=max(anchor[2]-anchor[0],anchor[3]-anchor[1]);bw=max(bb[2]-bb[0],bb[3]-bb[1])
            if dist>max(64,aw*2.5) or bw>max(aw*4,100) or bw<max(2,aw*.2):continue
            found.append((float(b.conf.item())-.002*dist,bb.tolist(),float(b.conf.item()),ci,name))
        return (max(found,key=lambda v:v[0]) if found else None),cv2.resize(image,(512,512))
    scan_every=max(1,round(a.scan_interval*rate));scan_count=0;scans=0;tiles_run=0;roll_queue=[];blk=0;blk_state={};rc=[];rpass=0;rs_center=None
    truncs=[];prev4=None;CM=None;cm_ok=False;vel=np.zeros(2);fixstats=Counter()
    import sys as _s;_s.path.insert(0,str(Path.home()/'air2air_pilot'/'scripts'));from mv_lib import Verifier;VER=Verifier(a.verify,stride)
    def all_offsets(H,W,T=320,ov=32):
        step=T-ov
        return [(ox,oy) for oy in list(range(0,H-T,step))+[H-T] for ox in list(range(0,W-T,step))+[W-T]]
    def roll_next(frame,center=None):
        # rolling scan: take the next chunk of the full-frame tile list; a new pass starts when the queue is empty.
        # When re-searching for a lost target, the pass is ordered nearest-first around the predicted position.
        nonlocal roll_queue
        if not roll_queue:
            offs=all_offsets(*frame.shape[:2])
            if center is not None:offs=sorted(offs,key=lambda o:(o[0]+160-center[0])**2+(o[1]+160-center[1])**2)
            roll_queue=offs
        chunk,roll_queue=roll_queue[:a.scan_chunk],roll_queue[a.scan_chunk:]
        return chunk,not roll_queue
    def tiled_scan(frame,T=320,ov=32,offs=None):
        nonlocal calls,tiles_run,blk
        off=offs if offs is not None else all_offsets(*frame.shape[:2],T,ov);tl=[frame[oy:oy+T,ox:ox+T] for ox,oy in off]
        if not tl:return []
        slog.extend([(ox,oy,T,'s') for ox,oy in off])
        rs=model.predict(tl,imgsz=T,conf=a.scan_conf,device=a.device,verbose=False,batch=128);calls+=1;tiles_run+=len(tl);blk+=len(tl);det=[]
        for r,(ox,oy) in zip(rs,off):
            for b,c in zip(r.boxes.xyxy.cpu().numpy(),r.boxes.conf.cpu().numpy()):
                if min(b[0],b[1])<2 or max(b[2],b[3])>T-2:continue   # truncated at tile border; overlapping tile sees it whole
                det.append(((b+np.array([ox,oy,ox,oy])).tolist(),float(c)))
        uniq=[]
        for b,c in sorted(det,key=lambda t:-t[1]):
            if all(np.linalg.norm(mid(b)-mid(u))>=16 for u,_ in uniq):uniq.append((b,c))
        uniq=[(b,c) for b,c in uniq if VER.accept(b)]
        return [b for b,_ in uniq[:3]]
    def local_offsets(frame,pred):
        H,W=frame.shape[:2];c=mid(pred);off=[]
        for dy in (-288,0,288):
            for dx in (-288,0,288):
                ox=int(np.clip(c[0]+dx-160,0,W-320));oy=int(np.clip(c[1]+dy-160,0,H-320))
                if (ox,oy) not in off:off.append((ox,oy))
        return sorted(off,key=lambda o:(o[0]+160-c[0])**2+(o[1]+160-c[1])**2)
    def local_step(frame,pred):
        """3x3 tiles around the prediction, spread over ~0.1 s (all 9 per sample at 10 Hz, 2 per frame at 60 Hz)."""
        nonlocal loc_queue
        if not loc_queue:loc_queue=local_offsets(frame,pred)
        ch,loc_queue=loc_queue[:LOC_CHUNK],loc_queue[LOC_CHUNK:]
        return local_search(frame,pred,pred,ch)
    def local_search(frame,pred,ref,off):
        nonlocal calls,tiles_run,blk
        c=mid(pred);tl=[frame[oy:oy+320,ox:ox+320] for ox,oy in off]
        rs=model.predict(tl,imgsz=320,conf=.4,device=a.device,verbose=False,batch=16);calls+=1;tiles_run+=len(tl);blk+=len(tl);cand=[];slog.extend([(ox,oy,320,'l') for ox,oy in off])
        rw=max(ref[2]-ref[0],ref[3]-ref[1])
        for r,(ox,oy) in zip(rs,off):
            for b,cf in zip(r.boxes.xyxy.cpu().numpy(),r.boxes.conf.cpu().numpy()):
                if min(b[0],b[1])<2 or max(b[2],b[3])>318:continue
                bb=(b+np.array([ox,oy,ox,oy])).tolist();bw=max(bb[2]-bb[0],bb[3]-bb[1])
                if not (rw/3<=bw<=rw*3+8):continue
                if not VER.accept(bb):continue
                cand.append((float(cf)-.0005*float(np.linalg.norm(mid(bb)-c)),bb))
        return max(cand)[1] if cand else None
    if a.scan_chunk<=0:a.scan_chunk=math.ceil(len(all_offsets(h,w))/(rate*a.scan_interval))
    print('rate',rate,'tiles',len(all_offsets(h,w)),'chunk',a.scan_chunk,'N_LOCAL',N_LOCAL,'N_CONF',N_CONF,'LOC_CHUNK',LOC_CHUNK,flush=True)
    try:
        while True:
            ok,frame=cap.read();index+=1
            if not ok:break
            if index%stride:continue
            if a.resize_w:frame=cv2.resize(frame,(w,h),interpolation=cv2.INTER_AREA)
            ts=index/fps
            if a.verify!='none':VER.push(frame)
            if a.seconds and ts>=a.seconds:break
            if a.track_fix:
                g4=cv2.resize(cv2.cvtColor(frame,cv2.COLOR_BGR2GRAY),None,fx=.25,fy=.25,interpolation=cv2.INTER_AREA)
                CM,cm_ok=cam_motion(prev4,g4) if prev4 is not None else (None,False);prev4=g4
            tick=time.perf_counter();samples+=1;blk=0;slog.clear();used_mog=state=='SEARCH';tested=0;hit=None;roi=None;panel=np.zeros((512,512,3),np.uint8);draw_candidates=[]
            if state=='SEARCH':
                if a.search=='mog2':
                    raw=cv2.cvtColor(cv2.resize(frame,(ww,hh),interpolation=cv2.INTER_AREA if a.mog_fix else cv2.INTER_LINEAR),cv2.COLOR_BGR2GRAY);mat,valid,aligned=estimate_transform(prev,raw,mat);prev=raw;warm+=1
                    stable=cv2.warpAffine(raw,mat[:2],(ww,hh),borderMode=cv2.BORDER_REFLECT);mask=mog.apply(cv2.GaussianBlur(stable,(3,3),0),learningRate=.01);mask=mask if a.mog_fix else cv2.medianBlur(mask,3);mask[valid==0]=0
                    _,boxes=collect_fix(mask) if a.mog_fix else collect_candidates(mask,cfg)
                    good=warm>round(rate) and aligned and cv2.countNonZero(mask)/mask.size<=.15 and len(boxes)<=250
                    if good:
                        inv=np.linalg.inv(mat);source=[(np.array(clip_source_box(transform_box(b,inv),ww,hh))*scale).tolist() for b in boxes]
                        tracks,nid=associate(tracks,boxes,source,index,cfg,nid)
                    else:
                        for tr in tracks:tr.mark_missing()
                        tracks=[tr for tr in tracks if tr.missing<=6]
                    proposals=[]
                    for tr in tracks:
                        net,eff=tr.motion()
                        if tr.missing==0 and tr.consecutive>=8 and net>=4 and eff>=.35:proposals.append((min(20,tr.consecutive)*net*eff,tr.last_source_box))
                    proposals.sort(key=lambda v:v[0],reverse=True)
                    anchors=([pending] if pending is not None else [])+[b for _,b in proposals[:8]]
                else:
                    warm=round(rate)+1
                    if a.scan_mode=='rollbest':
                        # rolling scan that keeps every candidate found during a pass, re-detects each one every frame,
                        # and locks the best (mean confidence, >=2 hits) only after a whole pass has been seen,
                        # so target choice matches a full-frame scan. Exception: after a loss, a confirmed candidate
                        # near the last position is locked at once.
                        anchors=[]
                        for c in rc:
                            rr=roi_for(c['box'],w,h);det,img=predict(frame,rr,c['box']);tested+=1
                            if det:c.update(box=det[1],hits=c['hits']+1,cs=c['cs']+det[2],miss=0,det=det,roi=rr,img=img)
                            else:c['miss']+=1
                        rc=[c for c in rc if c['miss']<3]
                        chunk,done=roll_next(frame);new=tiled_scan(frame,offs=chunk);scans+=int(done);rpass+=int(done);draw_candidates+=[tuple(map(int,b)) for b in new]
                        for b in new:
                            if any(np.linalg.norm(np.array(mid(b))-np.array(mid(c['box'])))<80 for c in rc):continue
                            rr=roi_for(b,w,h);det,img=predict(frame,rr,b);tested+=1
                            if det:rc.append(dict(box=det[1],hits=1,cs=det[2],miss=0,det=det,roi=rr,img=img))
                        rc=sorted(rc,key=lambda c:-c['cs'])[:5]
                        okc=[c for c in rc if c['hits']>=2 and c['miss']==0]
                        early=[c for c in okc if rs_center is not None and np.linalg.norm(np.array(mid(c['box']))-rs_center)<200]
                        pick=max(early,key=lambda c:c['cs']/c['hits']) if early else (max(okc,key=lambda c:c['cs']/c['hits']) if okc and rpass>=1 else None)
                        if pick:
                            hit,roi,panel=pick['det'],pick['roi'],pick['img'];state='YOLO';target=hit[1];locked_class=hit[3];miss=0;vel=np.zeros(2);last_strong=ts;template=make_template(frame,target);events.append({'time':ts,'event':'YOLO_ACQUIRED','box':target,'confidence':hit[2]});rc=[];rpass=0;rs_center=None;pending=None;pending_hits=0
                    elif a.scan_mode=='rolling':
                        if pending is None:
                            chunk,done=roll_next(frame);anchors=tiled_scan(frame,offs=chunk);scans+=int(done);draw_candidates+=[tuple(map(int,b)) for b in anchors]
                        else:anchors=[pending]
                    elif pending is None and scan_count%scan_every==0:
                        anchors=tiled_scan(frame);scans+=1;draw_candidates+=[tuple(map(int,b)) for b in anchors]
                    else:anchors=[pending] if pending is not None else []
                    scan_count+=1
                best=None
                for anchor in anchors[:8]:
                    rr=roi_for(anchor,w,h);det,img=predict(frame,rr,anchor);tested+=1;draw_candidates.append(rr)
                    if det and (best is None or det[2]>best[0][2]):best=(det,rr,img)
                if state!='SEARCH':pass
                elif best:
                    hit,roi,panel=best;consistent=pending is not None and np.linalg.norm(mid(hit[1])-mid(pending))<80
                    pending_hits=pending_hits+1 if consistent else 1;pending=hit[1];pend_miss=0
                    if pending_hits>=N_CONF:
                        state='YOLO';target=hit[1];locked_class=hit[3];miss=0;vel=np.zeros(2);last_strong=ts;template=make_template(frame,target);events.append({'time':ts,'event':'YOLO_ACQUIRED','box':target,'confidence':hit[2]})
                else:
                    pend_miss+=1
                    if pending is None or pend_miss>N_TOL:pending=None;pending_hits=0;pend_miss=0
            else:
                # Template initialized only by automatic, confirmed YOLO.
                # Used to position ROI, never counted as a YOLO detection.
                if a.track_fix:
                    base=recenter(target,warp_pt(CM,mid(target))) if (CM is not None and cm_ok) else list(target)
                    pred=recenter(base,mid(base)+vel);prev_c=mid(base);target=pred
                guided,location_score=locate_template(frame,target,template)
                anchor=guided if location_score>=.65 else target
                roi=roi_for(anchor,w,h,minimum=256)
                hit,panel=predict(frame,roi,anchor,locked_class,threshold=.10);tested=1
                if a.track_fix and hit is None and truncs:
                    tb=max(truncs)[1];roi=roi_for(tb,w,h,minimum=256);hit,panel=predict(frame,roi,tb,locked_class,threshold=.10);tested+=1;fixstats['recenter']+=1
                    if hit:fixstats['recenter_ok']+=1
                if a.track_fix and (hit is None or hit[2]<a.conf) and miss>=1:
                    lb=None
                    if miss<N_LOCAL:lb=local_step(frame,target);fixstats['local']+=1;tested+=LOC_CHUNK
                    elif a.scan_mode in('rolling','rollbest'):
                        # lost >=0.5 s: re-check the 3x3 tiles around the prediction every frame (target most likely nearby)
                        # plus one rolling chunk of the full frame, nearest-first
                        if miss==N_LOCAL:roll_queue=[]
                        lbl=local_step(frame,target);fixstats['local_lost']+=1
                        chunk,done=roll_next(frame,mid(target));cands=tiled_scan(frame,offs=chunk);scans+=int(done);fixstats['rescan_chunk']+=1;rw=max(target[2]-target[0],target[3]-target[1])
                        cands=[c for c in cands if rw/3<=max(c[2]-c[0],c[3]-c[1])<=rw*3+8];lb=lbl if lbl is not None else (cands[0] if cands else None)
                    elif (miss-N_LOCAL)%N_LOCAL==0:
                        cands=tiled_scan(frame);scans+=1;fixstats['rescan']+=1;rw=max(target[2]-target[0],target[3]-target[1])
                        cands=[c for c in cands if rw/3<=max(c[2]-c[0],c[3]-c[1])<=rw*3+8];lb=cands[0] if cands else None
                    if lb is not None:
                        r2=roi_for(lb,w,h,minimum=256);h2,p2=predict(frame,r2,lb,locked_class,threshold=.10);tested+=1
                        if h2 and h2[2]>=a.conf:hit,panel,roi=h2,p2,r2;location_score=1.0;fixstats['redetect_ok']+=1
                if hit and hit[2]<a.conf:
                    # Low-confidence detections are tentative and require both
                    # strong local image agreement and recent strong evidence.
                    if location_score<.75 or last_strong is None or ts-last_strong>1.5:
                        hit=None
                if hit:
                    if a.track_fix and hit[2]>=a.conf:
                        meas=mid(hit[1])-prev_c
                        vel=np.clip((1-VEL_A)*vel+VEL_A*meas,-VCLIP,VCLIP) if np.linalg.norm(meas)<VJUMP else vel*(.5**TS)
                    target=hit[1]
                    if hit[2]>=a.conf:
                        miss=0;last_strong=ts;template=make_template(frame,target);loc_queue=[]
                    else:miss+=1
                else:
                    miss+=1;vel=vel*VEL_DECAY
                    if location_score>=.65:target=anchor
                if miss>=max(1,round(a.lost_seconds*rate)):
                    hit=None
                    if True:
                        events.append({'time':ts,'event':'LOST_RESTART_MOG2' if a.search=='mog2' else 'LOST_RESTART_SCAN'});state='SEARCH';scan_count=0;roll_queue=sorted(all_offsets(h,w),key=lambda o:(o[0]+160-mid(target)[0])**2+(o[1]+160-mid(target)[1])**2) if a.scan_mode in('rolling','rollbest') else [];rc=[];rpass=0;rs_center=np.array(mid(target),float);target=None;pending=None;pending_hits=0;locked_class=None;mog,prev,mat,tracks,nid,warm=reset()
            status=('WARMUP' if warm<=round(rate) else 'SEARCH') if state=='SEARCH' else ('YOLO_DETECTED' if hit and hit[2]>=a.conf else 'YOLO_TENTATIVE' if hit else 'YOLO_MISSING')
            counts[status]+=1;slf.write(json.dumps({'f':index+1,'t':[(round(x*OUTS),round(y*OUTS),round(z*OUTS),k) for x,y,z,k in slog]})+'\n');blk_state.setdefault(status,[]).append(blk);preview=cv2.resize(frame,(1280,720));sx,sy=1280/w,720/h
            def rect(b,col):cv2.rectangle(preview,(round(b[0]*sx),round(b[1]*sy)),(round(b[2]*sx),round(b[3]*sy)),col,2)
            for b in draw_candidates:rect(b,(0,190,255))
            if roi:rect(roi,(255,150,0))
            if hit:
                rect(hit[1],(0,255,0) if hit[2]>=a.conf else (0,165,255));x,y,xx,yy=roi;bb=hit[1];cv2.rectangle(panel,(round((bb[0]-x)*512/(xx-x)),round((bb[1]-y)*512/(yy-y))),(round((bb[2]-x)*512/(xx-x)),round((bb[3]-y)*512/(yy-y))),(0,255,0),2)
                cv2.putText(panel,f'{hit[4]} {hit[2]:.2f}',(10,55),0,.7,(0,255,0),2)
            cv2.putText(preview,f'{ts:.2f}s {status} | MOG2 {"ON" if used_mog else "OFF"} | YOLO ROIs {tested}',(15,30),0,.65,(0,255,255),2)
            cv2.putText(panel,f'{ts:.2f}s {status}',(10,25),0,.6,(0,255,255),2)
            writers[0].write(preview);writers[1].write(panel)
            if samples%100==0 or (hit and len(events) and abs(events[-1]['time']-ts)<.001):cv2.imwrite(str(out/'images'/f'{ts:07.2f}_{status}.jpg'),preview)
            rss=proc.memory_info().rss/1048576;peak=max(peak,rss);coords=[v*OUTS for v in hit[1]] if hit and hit[2]>=a.conf else ['']*4
            cw.writerow(dict(zip(cw.fieldnames,[index+1,round(ts,6),status,int(used_mog),tested,int(hit is not None and hit[2]>=a.conf),hit[4] if hit else '',hit[2] if hit else '',*coords,json.dumps([round(v*OUTS) for v in roi] if roi else roi),miss,round(location_score,4),round((time.perf_counter()-tick)*1000,3),round(rss,2)])))
            if samples%100==0:log.flush();print(f'{ts:.1f}/{frames/fps:.1f}s {status}, events={len(events)}, elapsed={time.perf_counter()-start:.1f}s',flush=True)
    finally:
        cap.release();log.close();slf.close()
        for wr in writers:wr.release()
    for e in events:
        if 'box' in e:e['box']=[v*OUTS for v in e['box']]
    elapsed=time.perf_counter()-start;cpu=sum(proc.cpu_times()[:2])-cpu0
    report={'input':a.video,'weights':a.weights,'weights_sha256':hashlib.sha256(Path(a.weights).read_bytes()).hexdigest(),'args':vars(a),'mode':a.mode,'search':a.search,'scans':scans,'verify_stats':VER.stats,'track_fix_stats':dict(fixstats),'tiles_run':tiles_run,'mog_fix':a.mog_fix,'resize_w':a.resize_w,'consts':dict(N_LOCAL=N_LOCAL,N_CONF=N_CONF,N_TOL=N_TOL,LOC_CHUNK=LOC_CHUNK,scan_chunk=a.scan_chunk),'source_fps':fps,'source_frames':frames,'source_duration':frames/fps,'sample_rate':rate,'samples':samples,'elapsed_seconds':elapsed,'pipeline_sample_fps':samples/elapsed,'process_cpu_seconds':cpu,'cpu_percent_one_core_100':cpu/elapsed*100,'cpu_percent_machine_normalized':cpu/elapsed*100/psutil.cpu_count(),'logical_cpus':psutil.cpu_count(),'peak_sampled_rss_mb':peak,'yolo_calls':calls,'blocks_per_sample':{k:{'n':len(v),'mean':float(np.mean(v)),'p99':float(np.percentile(v,99)),'max':int(max(v))} for k,v in blk_state.items()},'blocks_max':max((max(v) for v in blk_state.values()),default=0),'states':dict(counts),'events':events,'notes':'Causal decisions, no manual ROI. Offline sampled file evaluation, not live-board 60fps. CPU time excludes model load; RSS includes model. Detection confidence is not ground truth.'}
    (out/'data/report.json').write_text(json.dumps(report,indent=2),encoding='utf-8');print('OUTPUT',out,flush=True);print(json.dumps(report,indent=2),flush=True)
if __name__=='__main__':main()


