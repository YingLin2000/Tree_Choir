"""Render the threshold scene for the website (run after blender_threshold.py).

  web/blender/field_clip.jpg, field_plain.jpg, field_pareidolia.jpg   one still per model
  web/blender/threshold.mp4                                            40 s with sound

The video render is started in the background inside Blender (it shows Blender's
render window) so the MCP call returns at once.

    py pareidolia\\blender_render.py            stills and video
    py pareidolia\\blender_render.py stills     stills only
"""
import os
import sys

from blender_threshold import ROOT, send

OUT = os.path.join(ROOT, "web", "blender").replace("\\", "/")

CODE = r'''
import bpy
s = bpy.context.scene
eng = [e.identifier for e in bpy.types.RenderSettings.bl_rna.properties["engine"].enum_items]
s.render.engine = "BLENDER_EEVEE_NEXT" if "BLENDER_EEVEE_NEXT" in eng else ("BLENDER_EEVEE" if "BLENDER_EEVEE" in eng else eng[0])
s.render.resolution_x, s.render.resolution_y, s.render.resolution_percentage = 1600, 1000, 100
cam = s.camera
files = []
# stills: one per field, the plane at the middle threshold
th = bpy.data.objects["threshold"]
s.frame_set(1)
kids = [o for o in bpy.data.objects if o.parent == th]
for name, frame in (("clip", 140), ("plain", 520), ("pareidolia", 860)):
    s.frame_set(frame)
    dz = (0.15 + 0.5 * 5.0) - th.matrix_world.translation.z    # same threshold (0.5) in every still
    for k in kids: k.location.z = dz
    try: s.render.image_settings.media_type = "IMAGE"         # Blender 5: left on VIDEO after a video render
    except Exception: pass
    s.render.image_settings.file_format = "JPEG"; s.render.image_settings.quality = 88
    s.render.filepath = "__OUT__/field_%s.jpg" % name
    bpy.ops.render.render(write_still=True); files.append(s.render.filepath)
for k in kids: k.location.z = 0
if __VIDEO__:
    s.render.resolution_percentage = 75
    try: s.render.image_settings.media_type = "VIDEO"        # Blender 5
    except Exception: pass
    s.render.image_settings.file_format = "FFMPEG"
    s.render.ffmpeg.format = "MPEG4"; s.render.ffmpeg.codec = "H264"
    s.render.ffmpeg.constant_rate_factor = "MEDIUM"; s.render.ffmpeg.audio_codec = "AAC"
    s.render.ffmpeg.audio_bitrate = 192
    s.render.filepath = "__OUT__/threshold.mp4"
    s.frame_set(1)
    bpy.ops.render.render("INVOKE_DEFAULT", animation=True)
    files.append(s.render.filepath + " (rendering in Blender)")
result = {"engine": s.render.engine, "files": files}
'''

if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    video = not (len(sys.argv) > 1 and sys.argv[1] == "stills")
    send(CODE.replace("__OUT__", OUT).replace("__VIDEO__", "True" if video else "False"))
