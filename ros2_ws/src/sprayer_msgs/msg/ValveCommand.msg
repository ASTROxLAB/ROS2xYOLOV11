# /sprayer/hw/valve_cmd: sprayer_control -> hardware bridge (Reliable).
# Sent on every change and at least heartbeat_hz times per second (default 50), also when all valves are closed.
# Safety contract: the bridge stops forwarding when no message arrives for 0.1 s, and the valve board closes
# every valve on its own when it hears nothing for 0.2 s.
std_msgs/Header header  # stamp = time the command was made (node clock)
uint32 seq              # +1 per message; a jump means messages were lost
uint32 open_mask        # bit k set = solenoid channel k + 1 open (channels 1..24; bits 24..31 always 0)
