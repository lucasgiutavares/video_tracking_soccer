cd "/cbf/Video Tracking/video_tracking_soccer/RF-DETR"
for m in "$@"; do
  a=$(python3 -c "print(($m-1)*60+3.8-12)"); 
  ts=$(python3 -c "print(' '.join(str(round($a+4*k,1)) for k in range(20)))")
  python3 dev/frames.py original/psg_barca_tactical_pt.mp4 saida/_dev/gt$m $ts --sheet 4 --w 640 &
done; wait
