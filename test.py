import pyrealsense2 as rs
ctx = rs.context()
print("devices:", ctx.query_devices().size())
for i, dev in enumerate(ctx.query_devices()):
    print(i, dev.get_info(rs.camera_info.name), dev.get_info(rs.camera_info.serial_number))

