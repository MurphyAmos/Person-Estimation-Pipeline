import cv2
from ultralytics import YOLO

def get_person_info(CAMERA_PATH, FRAME_COUNT, TARGET_FRAME_RATIO,POSE_MODEL,DEPTH_MODEL,SEG_MODEL):
    #VIDEO CONFIG SETTINGSRRR
    CAMERA_PATH = cv2.VideoCapture(CAMERA_PATH)

    #get resolution    
    src_width = CAMERA_PATH.get(cv2.CAP_PROP_FRAME_WIDTH)
    src_height = CAMERA_PATH.get(cv2.CAP_PROP_FRAME_HEIGHT)

    #force scale each video...
    ##if width is bigger go on width else go on height for verticle
    if src_width >= src_height:
        scale = TARGET_FRAME_RATIO / src_width
    else:
        scale = TARGET_FRAME_RATIO / src_height
    width = int(src_width * scale)
    height = int(src_height * scale)

    count= 0
    while True:
        count+=1
        ##we only take in every nth skipped frame if not just move over it 
        if count % FRAME_COUNT != 0:
            success = CAMERA_PATH.grab()
            if not success:
                break
            continue
        success, frame = CAMERA_PATH.read()
        if not success:
            break
        #if we get a frame
        if success:
            #resize and call upon models
            frame = cv2.resize(frame,(width, height), interpolation=cv2.INTER_LINEAR)

            results_1 = POSE_MODEL(frame)  # predict on an image
            # xy = result_1.keypoints.xy  # x and y coordinates
            # xyn = result_1.keypoints.xyn  # normalized
            # kpts = result_1.keypoints.data  # x, y, visibility (if available)
            result_frame = DEPTH_MODEL(frame,retina_masks=True)
            #layer models ontop of each other 
            annotated_frame = results_1[0].plot()
            annotated_frame = result_frame[0].plot(img=annotated_frame)

            #pull depth data for segment to get distance
            results_2 = result_frame[0].depth.data  # predict on an image
            #call segment model
            seg = SEG_MODEL(frame, retina_masks=True, classes=[0])[0]

            if seg.masks is not None:
                for mask, cls,box  in zip(seg.masks.data.bool(), seg.boxes.cls,seg.boxes.xyxy):
                    values = results_2[mask & (results_2 > 0)]  # valid depth pixels inside this mask
                    if values.numel():
                        x1, y1, x2, y2 = map(int, box.tolist())
                        #create label to load onto annotated_frame
                        label = f"{seg.names[int(cls)]}: {values.median():.2f} m"
                        cv2.putText(
                            annotated_frame,
                            label,
                            (x1, max(20, y1 - 10)),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.7,
                            (0, 255, 0),
                            2
                        )
            #show frame or break if "q"
            cv2.imshow("Pose Estimation", annotated_frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    cv2.destroyAllWindows()

def main():
    # Load the model
    model_pose = YOLO("yolo26n-pose.pt")
    model_depth = YOLO("yolo26n-depth.pt")
    model_seg = YOLO("yolo26n-seg.pt")
    #set function config        
    CAMERA_PATH= 0
    FRAME_COUNT = 2
    FRAME_RATIO = 360


    get_person_info(CAMERA_PATH, FRAME_COUNT, FRAME_RATIO, model_pose, model_depth,model_seg)

if __name__ == "__main__":
    main()
