from gym_duckietown.tasks.task_solution import TaskSolution
import cv2
import numpy as np

class DontCrushDuckieTaskSolution(TaskSolution):
    def __init__(self, generated_task):
        super().__init__(generated_task)

    def calculate_yellow_pixels(self,obs):
        img = np.ascontiguousarray(obs)
        mask = cv2.inRange(img,(128,0,0),(255,128,128))
        cnt = cv2.countNonZero(mask)
        print(cnt)
        return cnt
    
    def solve(self):
        env = self.generated_task['env']
        linear_velocity = 1
        angular_velocity = 0
        obs, _, _, _ = env.step([linear_velocity, angular_velocity])
        while self.calculate_yellow_pixels(obs) < 2000:
            obs, _, _, _ = env.step([linear_velocity, angular_velocity])
            env.render()