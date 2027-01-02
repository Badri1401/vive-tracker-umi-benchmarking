#!/bin/sh
# Added for this Jetson: ffmpeg 4.4 has no -fps_mode (vb/ego.py uses it). -vsync is its old name.
# Delete this file once the system ffmpeg is 5.1 or newer.
n=$#
while [ "$n" -gt 0 ]; do
  a=$1; shift
  [ "$a" = "-fps_mode" ] && a=-vsync
  set -- "$@" "$a"; n=$((n-1))
done
exec /usr/bin/ffmpeg "$@"
