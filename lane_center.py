from gym_duckietown.tasks.task_solution import TaskSolution
import math
import cv2
import numpy as np
import time

class LaneCenterTaskSolution(TaskSolution):
    def __init__(self, generated_task):
        super().__init__(generated_task)

    def normalise_angle(self,ang):
        return (ang + math.pi) % (2 * math.pi) - math.pi
    
    def fit_single_line_from_segments(self,lines):
        pts = lines.reshape(-1, 2).astype(np.float32)
        vx, vy, x0, y0 = cv2.fitLine(pts, cv2.DIST_L2, 0, 0.01, 0.01)
        vx, vy, x0, y0 = vx[0], vy[0], x0[0], y0[0]
        t = (pts[:, 0] - x0) * vx + (pts[:, 1] - y0) * vy
        return x0 + t.min() * vx, y0 + t.min() * vy, x0 + t.max() * vx, y0 + t.max() * vy

    def get_direction_from_obs(self,obs):
        h, w, _ = obs.shape
        hsv = cv2.cvtColor(obs, cv2.COLOR_RGB2HSV)
        lower_yellow = np.array([10, 100, 100])
        upper_yellow = np.array([40, 255, 255])
        lower_gray= np.array([20, 0, 150])
        upper_gray = np.array([60, 40, 170])
        mask_yellow = cv2.inRange(hsv, lower_yellow, upper_yellow)
        mask_gray = cv2.inRange(hsv, lower_gray, upper_gray)
        mask_yellow[:, w//2:] = 0
        mask_gray[:, :w//2] = 0
        lines_yellow = cv2.HoughLinesP(cv2.Canny(mask_yellow, 50, 150), rho=1, theta=np.pi/180, threshold=20, minLineLength=20, maxLineGap=10)
        lines_gray = cv2.HoughLinesP(cv2.Canny(mask_gray, 50, 150), rho=1, theta=np.pi/180, threshold=20, minLineLength=20, maxLineGap=10)
        if lines_yellow is None or len(lines_yellow) == 0 or lines_gray is None or len(lines_gray) == 0:
            return 0, 0, False
        x1y, y1y, x2y, y2y = self.fit_single_line_from_segments(lines_yellow)
        x1g, y1g, x2g, y2g = self.fit_single_line_from_segments(lines_gray)
        if abs(y2y-y1y) < 1e-6 or abs(y2g-y1g) < 1e-6:
            return 0, 0, False
        if y1y < y2y:
            x2y, y2y, x1y, y1y = x1y, y1y,x2y, y2y
        if y1g < y2g:
            x2g, y2g, x1g, y1g = x1g, y1g,x2g, y2g    
        x_left = x1y + ((h * 0.85 - y1y) / (y2y - y1y)) * (x2y - x1y)
        x_right = x1g + ((h * 0.85 - y1g) / (y2g - y1g)) * (x2g - x1g)
        x_lane_center = 0.5 * (x_left + x_right)
        lateral_err = (x_lane_center - w / 2.0) / (w / 2.0)
        ang_left = math.atan2(x2y - x1y, -y2y + y1y)
        ang_right = math.atan2(x2g - x1g, -y2g + y1g)
        heading_err = (ang_left + ang_right)/2
        return lateral_err, heading_err, True

    def solve(self):
        env = self.generated_task["env"]
        linear_velocity = 0.0
        angular_velocity = 0.0
        prev_err = 0.0
        prev_time = time.monotonic()
        while True:
            obs, _, _, _ = env.step([linear_velocity, angular_velocity])
            env.render()
            now = time.monotonic()
            dt = max(now - prev_time, 1e-3)
            prev_time = now
            lat_err, ang_err, is_find = self.get_direction_from_obs(obs)
            if not is_find or abs(self.normalise_angle(env.cur_angle)) > math.pi/2:
                linear_velocity = 0.0
                angular_velocity = -0.5
                prev_err = 0.0
                continue
            total_err = 1.2 * lat_err + 0.8 * ang_err
            d_err = (total_err - prev_err) / dt
            prev_err = total_err
            angular_velocity = float(np.clip(-(1.0 * total_err + 0.15 * d_err), -2.0, 2.0))
            if abs(lat_err) < 0.04 and abs(ang_err) < 0.05:
                linear_velocity = 0.0
                angular_velocity = 0.0
                break   
            err_mag = min(abs(lat_err) + abs(ang_err), 1.0)
            linear_velocity = float(np.clip(0.35 * (1.0 - 0.7 * err_mag), 0.05, 0.35))

            
