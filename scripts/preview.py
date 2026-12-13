"""Render the dance to a video: blender -b <sugar_push.blend> --python preview.py -- <out.mp4>"""
import os
import sys

import bpy

S = bpy.context.scene
im = S.render.image_settings
if hasattr(im, "media_type"):
    im.media_type = "VIDEO"
im.file_format = "FFMPEG"
S.render.ffmpeg.format = "MPEG4"
S.render.ffmpeg.codec = "H264"
S.render.ffmpeg.constant_rate_factor = "HIGH"
S.render.use_file_extension = False
S.render.filepath = os.path.abspath(sys.argv[sys.argv.index("--") + 1])
bpy.ops.render.render(animation=True)
print("VIDEO", S.render.filepath, os.path.getsize(S.render.filepath) // 1000, "kB")
