from gym_duckietown.tasks.task_solution import TaskSolution
import math

class StraightCornerTaskSolution(TaskSolution):
    def __init__(self, generated_task):
        super().__init__(generated_task)

    def calculate_dist(self,a,b):
        return math.hypot(a[0]-b[0],a[-1]-b[-1])
  
    def solve(self):
        env = self.generated_task['env']
        target_coordinates = self.generated_task['target_coordinates'][-1]
        linear_velocity = 0.5
        angular_velocity = 0
        while (self.calculate_dist(env.cur_pos,target_coordinates))>0.1:
            obs, _, _, _ = env.step([linear_velocity, angular_velocity])
            env.render()
