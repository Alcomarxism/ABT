from gym_duckietown.tasks.task_solution import TaskSolution
from collections import deque
import math
import time
import cv2
import numpy as np

class RandomMapAggressiveTaskSolution(TaskSolution):
    def __init__(self, generated_task):
        super().__init__(generated_task)

    def calculate_red_pixels(self,obs):
        h, w, _ = obs.shape
        y1, y2 = h // 4, 3*h // 4
        x1, x2 = w // 4, 3*w // 4
        mask = cv2.inRange(obs,(128,0,0),(255,255,128))
        mask[:y1, :] = 0
        mask[y2:, :] = 0
        mask[:, :x1] = 0
        mask[:, x2:] = 0
        cnt = cv2.countNonZero(mask)
        print(cnt)
        return cnt
    
    def normalise_angle(self,ang):
        return (ang + math.pi) % (2 * math.pi) - math.pi

    def calculate_dist(self,a,b):
        return math.hypot(a[0]-b[0],a[-1]-b[-1])

    def calculate_ang_to_target(self,a,b):
        return math.atan2(-b[-1]+a[-1],b[0]-a[0])

    def find_path_bfs(self,env,coordinate_start,coordinate_end):
        tile_start = env.get_grid_coords(coordinate_start)
        tile_end =  env.get_grid_coords(coordinate_end)
        queue = deque([tile_start])
        came_from = {tile_start:None}
        while queue:
            x, y = queue.popleft()
            if (x, y) == tile_end:
                break
            for dx, dy in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                new_tile = (x+dx,y+dy)
                tile = env._get_tile(new_tile[0],new_tile[1])
                if tile and tile['drivable'] and new_tile not in came_from:
                    came_from[new_tile] = (x, y)
                    queue.append(new_tile)
                        
        path = []
        cur = tile_end
        while cur is not None:
            path.append((cur[0],cur[1]))
            cur = came_from[cur]
        path.reverse()
        waypoints = [coordinate_start]
        for i in range(1,len(path)-1):
            dx = path[i+1][0]-path[i-1][0]
            dy = path[i+1][1]-path[i-1][1]
            if dx==2:
                waypoints.append(((path[i][0] + 0.5) * 0.585,0,(path[i][1] + 0.8) * 0.585))
            elif dx==-2:
                waypoints.append(((path[i][0] + 0.5) * 0.585,0,(path[i][1] + 0.2) * 0.585))
            elif dy==2:
                waypoints.append(((path[i][0] + 0.2) * 0.585,0,(path[i][1] + 0.5) * 0.585))
            elif dy==-2:
                waypoints.append(((path[i][0] + 0.8) * 0.585,0,(path[i][1] + 0.5) * 0.585))
            elif dx==1 and dy==1:
                waypoints.append(((path[i][0] + 0.3) * 0.585,0,(path[i][1] + 0.7) * 0.585))
            elif dx==-1 and dy==-1:
                waypoints.append(((path[i][0] + 0.7) * 0.585,0,(path[i][1] + 0.3) * 0.585))
            elif dx==-1 and dy==1:
                waypoints.append(((path[i][0] + 0.3) * 0.585,0,(path[i][1] + 0.3) * 0.585))
            elif dx==1 and dy==-1:
                waypoints.append(((path[i][0] + 0.7) * 0.585,0,(path[i][1] + 0.7) * 0.585))
            else:
                waypoints.append(((path[i][0] + 0.5) * 0.585,0,(path[i][1] + 0.5) * 0.585))
        waypoints.append(coordinate_end)
        return waypoints
    
    def solve(self):
        env = self.generated_task['env']
        target_coordinates = self.generated_task['target_coordinates'][-1]
        path = self.find_path_bfs(env,env.cur_pos,target_coordinates)
        prev_time = time.monotonic()
        prev_ang_err = None
        linear_velocity = 0
        angular_velocity = 0
        while path:
            obs, _, _, _ = env.step([linear_velocity, angular_velocity])
            env.render()
            dist_err = self.calculate_dist(env.cur_pos,path[0])
            ang_err = self.normalise_angle(self.calculate_ang_to_target(env.cur_pos,path[0]) - env.cur_angle)
            if dist_err <= 0.1:
                prev_ang_err = None
                path = path[1:]
                continue
            now = time.monotonic()
            dt = max(now - prev_time, 1e-3)
            prev_time = now
            d_ang_err = 0 if prev_ang_err is None else self.normalise_angle(ang_err - prev_ang_err) / dt 
            angular_velocity = 2.4 * ang_err + 0.35 * d_ang_err
            rp = np.clip((10000-self.calculate_red_pixels(obs))/1000,0.0,1.0)
            linear_velocity = 0.5*rp if abs(ang_err) < 0.25 else 0
            prev_ang_err = ang_err
            