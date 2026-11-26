# One tracked plant seen by one camera.
builtin_interfaces/Time capture_stamp   # when the camera captured the frame (use for actuation timing)
int32 camera_id
int32 track_id                          # persistent per camera (ByteTrack)
int32 class_id
string class_name                       # model class name, e.g. "crop" / "weed"
float32 score
bool is_target                          # class is one of the node's target_classes (task-dependent)
sensor_msgs/RegionOfInterest bbox       # pixels of this camera's image
StemRootPoint root                      # stem-root point, pixels of this camera's image
float32 vx_px                           # track image velocity (px / frame), ego-motion when on the ground
float32 vy_px
bool ground_valid                       # true when the camera has a ground homography
float32 ground_x_mm                     # root on the ground plane (camera homography frame), mm
float32 ground_y_mm
uint8[] mask_contour                    # outer contour as little-endian uint16 (x, y) pairs (publish_contours)
bool spray_triggered                    # task: actuate now (first time the target root crosses the trigger band)
bool lockout_blocked                    # task: suppressed, near a recent actuation (duplicate after an ID switch)
