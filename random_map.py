from gym_duckietown.tasks.task_solution import TaskSolution
from collections import deque
import math
import time

class RandomMapTaskSolution(TaskSolution):
    def __init__(self, generated_task):
        super().__init__(generated_task)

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
            path.append(((cur[0] + 0.5) * 0.585,0,(cur[1] + 0.5) * 0.585))
            cur = came_from[cur]
        path.reverse()
        return path
    
    def solve(self):
        env = self.generated_task['env']
        target_coordinates = self.generated_task['target_coordinates'][-1]
        path = self.find_path_bfs(env,env.cur_pos,target_coordinates)
        prev_time = time.monotonic()
        prev_ang_err = None
        while path:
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
            linear_velocity = 0.5 if abs(ang_err) < 0.25 else 0
            prev_ang_err = ang_err
            obs, _, _, _ = env.step([linear_velocity, angular_velocity])
            env.render()