"""Portable metrics, matching the original evaluation definitions."""
import numpy as np


def ious(box, boxes, ioa=False):
    boxes = np.asarray(boxes,dtype=np.float32).reshape(-1,4)
    if len(boxes)==0:
        return np.zeros(0,np.float32)
    lt = np.maximum(box[:2], boxes[:,:2]); rb = np.minimum(box[2:],boxes[:,2:])
    inter = np.maximum(0,rb-lt).prod(1)
    area = max(0,box[2]-box[0])*max(0,box[3]-box[1])
    other = np.maximum(0,boxes[:,2:]-boxes[:,:2]).prod(1)
    return inter/np.maximum(area if ioa else area+other-inter,1e-7)


def detection_metrics(rows,predictions,iou=.5,confidence=.01):
    events, total_gt = [], sum(len(row["boxes"]) for row in rows)
    per_image = []
    for row,pred in zip(rows,predictions):
        gt = np.array([b["bbox_xyxy"] for b in row["boxes"]],np.float32).reshape(-1,4)
        ignored = np.array([b["bbox_xyxy"] for b in row["ignore_boxes"]],np.float32).reshape(-1,4)
        matched = np.zeros(len(gt),bool)
        counts = {"tp":0,"fp":0,"ignored":0}
        for det in pred:
            if det[4]<confidence:
                continue
            overlaps = ious(det[:4],gt)
            overlaps[matched] = -1
            j = int(np.argmax(overlaps)) if len(overlaps) else -1
            if j>=0 and overlaps[j]>=iou:
                matched[j] = True; event=1;counts["tp"]+=1
            elif len(ignored) and np.max(ious(det[:4],ignored,ioa=True))>=.5:
                counts["ignored"]+=1
                continue
            else:
                event=0;counts["fp"]+=1
            events.append((float(det[4]),event))
        counts["fn"] = int((~matched).sum())
        per_image.append(counts)
    events.sort(key=lambda e:e[0],reverse=True)
    tps = np.cumsum([e[1] for e in events]);fps=np.cumsum([1-e[1] for e in events])
    recalls = tps/max(total_gt,1);precisions=tps/np.maximum(tps+fps,1)
    ap = float(np.mean([precisions[recalls>=r].max() if np.any(recalls>=r) else 0. for r in np.linspace(0,1,101)]))
    tp,fp = sum(r["tp"] for r in per_image),sum(r["fp"] for r in per_image)
    precision=tp/max(tp+fp,1);recall=tp/max(total_gt,1)
    return {"ap":ap,"iou":iou,"confidence":confidence,"gt":total_gt,"tp":tp,"fp":fp,
            "fn":total_gt-tp,"ignored_detections":sum(r["ignored"] for r in per_image),
            "precision":precision,"recall":recall,"f1":2*precision*recall/max(precision+recall,1e-9)}


def presence_metrics(rows,predictions,confidence):
    # Runtime presence uses actual predicted boxes, without GT-based ignore filtering.
    gt=np.array([bool(r["boxes"]) for r in rows]);pred=np.array([np.any(p[:,4]>=confidence) for p in predictions])
    tp=int((gt&pred).sum());tn=int((~gt&~pred).sum());fp=int((~gt&pred).sum());fn=int((gt&~pred).sum())
    p=tp/max(tp+fp,1);r=tp/max(tp+fn,1)
    return {"accuracy":(tp+tn)/len(gt),"precision":p,"recall":r,"f1":2*p*r/max(p+r,1e-9),
            "balanced_accuracy":(r+tn/max(tn+fp,1))/2,"confusion_true_rows_pred_columns":[[tn,fp],[fn,tp]],
            "majority_baseline":float(max(gt.sum(),(~gt).sum())/len(gt))}


def metrics(rows,pred,threshold):
    aps=[detection_metrics(rows,pred,iou=float(t))['ap'] for t in np.arange(.5,.951,.05)]
    return dict(ap50=aps[0],ap75=aps[5],map50_95=float(np.mean(aps)),images=len(rows),people=sum(len(r['boxes']) for r in rows),
                detection=detection_metrics(rows,pred,confidence=threshold),presence=presence_metrics(rows,pred,threshold))
