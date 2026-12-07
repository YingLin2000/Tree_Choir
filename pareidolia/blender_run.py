"""Send a snippet of Python to Blender through the MCP add-on and print the reply.

    py pareidolia\\blender_run.py some_code.py
"""
import sys

from blender_threshold import send

if __name__ == "__main__":
    send(open(sys.argv[1], encoding="utf-8").read())
