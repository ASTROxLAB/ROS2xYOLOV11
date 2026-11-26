# Image strip covered by one nozzle. Pixels are in the camera image as captured (e.g. 1280 wide).
uint8 nozzle_id        # nozzle index (1..24)
uint8 zone_id          # zone this nozzle belongs to (kept for the app; the sprayer does not use it)
float32 zone_width     # width covered by this nozzle, in pixels
float32 zone_start_x   # start of the zone in the image frame, in pixels
uint8 camera_id        # v0.2: camera whose image these pixels belong to (0, 1, ...)
