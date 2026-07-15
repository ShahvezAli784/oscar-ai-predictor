"""Custom exception handling for the Oscar Predictor project."""
import sys


def error_message_detail(error: Exception, error_detail: sys) -> str:
    _, _, exc_tb = error_detail.exc_info()
    file_name = exc_tb.tb_frame.f_code.co_filename if exc_tb else "unknown"
    line_number = exc_tb.tb_lineno if exc_tb else -1
    return (
        f"Error occurred in script [{file_name}] "
        f"at line [{line_number}] - message: [{str(error)}]"
    )


class CustomException(Exception):
    """Standardized exception wrapper carrying file/line context."""

    def __init__(self, error_message: Exception, error_detail: sys = sys):
        super().__init__(str(error_message))
        self.error_message = error_message_detail(error_message, error_detail)

    def __str__(self) -> str:
        return self.error_message
