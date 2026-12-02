import subprocess

WORLD = "fast_world"
ROBOT = "my_robot"

RESPAWN_POINTS = {
    "line_3": {"x": 4.0588, "y": 2.3061, "qz": 0.99991421, "qw": -0.01309848},
    # add the rest as you record them
}

def respawn(name, z=0.05):
    p = RESPAWN_POINTS[name]
    req = (f'name: "{ROBOT}", '
           f'position: {{x: {p["x"]}, y: {p["y"]}, z: {z}}}, '
           f'orientation: {{x: 0.0, y: 0.0, z: {p["qz"]}, w: {p["qw"]}}}')
    result = subprocess.run(
        ["gz", "service", "-s", f"/world/{WORLD}/set_pose",
         "--reqtype", "gz.msgs.Pose", "--reptype", "gz.msgs.Boolean",
         "--timeout", "2000", "--req", req],
        capture_output=True, text=True)
    return "true" in result.stdout.lower()