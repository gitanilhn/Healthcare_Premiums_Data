
import sys
class CustomException(Exception):
    def __init__(self,error):
        super().__init__(str(error))
        _,_,tb=sys.exc_info()
        self.file=tb.tb_frame.f_code.co_filename if tb else "Unknown"
        self.line=tb.tb_lineno if tb else -1
    def __str__(self):
        return f"{super().__str__()} (File: {self.file}, Line: {self.line})"
