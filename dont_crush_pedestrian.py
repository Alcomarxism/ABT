from gym_duckietown.tasks.task_solution import TaskSolution
import cv2
import numpy as np

class DontCrushPedestrianTaskSolution(TaskSolution):
    def __init__(self, generated_task):
        super().__init__(generated_task)

    def calculate_yellow_pixels_at_center(self,obs):
        h, w, _ = obs.shape
        y1, y2 = h // 5, h // 2
        x1, x2 = w // 5, 4*w // 5
        mask = cv2.inRange(obs,(128,0,0),(255,128,128))
        mask[:y1, :] = 0
        mask[y2:, :] = 0
        mask[:, :x1] = 0
        mask[:, x2:] = 0
        cnt = cv2.countNonZero(mask)
        print(cnt)
        return cnt
    
    def solve(self):
        env = self.generated_task['env']
        target_coordinates = self.generated_task['target_coordinates'][-1]
        linear_velocity = 0
        angular_velocity = 0
        obs, _, _, _ = env.step([linear_velocity, angular_velocity])
        env.render()
        prev_yellow = self.calculate_yellow_pixels_at_center(obs)
        stop_timer = 0
        while abs(target_coordinates[0]-env.cur_pos[0])>0.1:
            linear_velocity = 0 if stop_timer else 0.5                
            obs, _, _, _ = env.step([linear_velocity, angular_velocity])
            env.render()
            yellow = self.calculate_yellow_pixels_at_center(obs)
            if abs(yellow -prev_yellow) > 100:
                stop_timer = 20
            stop_timer = stop_timer-1 if stop_timer else 0
            prev_yellow = yellow


