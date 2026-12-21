from abc import ABC, abstractmethod


class AbstractEHRTask(ABC):
    """
    Abstract class for EHR tasks.
    """

    @classmethod
    def get_task_id(cls):
        raise NotImplementedError
    
    def __init__(self, task_id: int) -> None:
        self.task_id = task_id
        
    @abstractmethod
    def setup(self):
        """
        Set up everything needed to execute the task.
        
        Returns:
            goal: str, goal of the task
            info: dict, custom information from the task
        """
    
    def teardown(self) -> None:
        """
        Release resources created by the task.
        """
        pass

    
    def setup_goal(self) -> tuple[str, dict]:
        return "", {}
