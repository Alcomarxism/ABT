from gym_duckietown.tasks.task_solution import TaskSolution
from gym_duckietown.objects import TrafficLightObj

class TrafficlightTaskSolution(TaskSolution):
    def __init__(self, generated_task):
        super().__init__(generated_task)
    
    def solve(self):
        env = self.generated_task['env']
        target_coordinates = self.generated_task['target_coordinates'][-1]
        linear_velocity = 0
        angular_velocity = 0
        tls = [obj for obj in env.objects if isinstance(obj, TrafficLightObj)]
        while True:
            cur_pos = env.cur_pos
            if abs(cur_pos[0]-target_coordinates[0])<0.1:
                break
            for tl in tls:
                if tl.pattern != 1:
                    dist = tl.pos[0]-cur_pos[0]
                    if dist>0 and dist < 0.75:
                        linear_velocity = 0
                        break
            else:
                linear_velocity = 0.5
            obs, _, _, _ = env.step([linear_velocity, angular_velocity])
            env.render()
