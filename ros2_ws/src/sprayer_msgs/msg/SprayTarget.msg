# One plant to spray, reported once, when its stem point reaches the trigger line.
builtin_interfaces/Time capture_stamp   # when the camera took the picture (node clock); spray timing starts here
uint8 camera_id                         # camera that saw it (0, 1, ...)
int32 track_id                          # vision track id (for the logs)
string class_name                       # model class, e.g. "weed" or "crop"
float32 score                           # detection confidence, 0..1
float32 x_px                            # stem point in that camera's image, pixels (selects the nozzle)
float32 y_px
