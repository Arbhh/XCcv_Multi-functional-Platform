"""桥命令的业务性失败：code 回传页面（busy/unsupported/bad_args/...）。"""


class BridgeError(Exception):
    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code
