
from gym_duckietown.tasks.task_solution import TaskSolution
import cv2
import numpy as np

class Ride3MDuckiebotTaskSolution(TaskSolution):
    def __init__(self, generated_task):
        super().__init__(generated_task)

    def calculate_red_pixels(self,obs):
            img = np.ascontiguousarray(obs)
            mask = cv2.inRange(img,(128,0,0),(255,255,128))
            cnt = cv2.countNonZero(mask)
            print(cnt)
            return cnt
    
    def solve(self):
        env = self.generated_task['env']
        linear_velocity = 0
        angular_velocity = 0
        start_pos = env.cur_pos
        while env.cur_pos[0]-start_pos[0]<=3:
            obs, _, _, _ = env.step([linear_velocity, angular_velocity])
            env.render()
            error = 20000 - self.calculate_red_pixels(obs)
            linear_velocity = np.clip(2e-5 * error, 0.0, 0.5)
