"""요청을 거부하거나 작업이 실패한 이유를 번호와 코드로 전달합니다."""


class ApiError(Exception):
    """HTTP 응답으로 바꿀 수 있는 오류입니다."""

    def __init__(self, status, code, message):
        self.status, self.code, self.message = status, code, message
        super().__init__(message)


def storage_unavailable():
    """접속 주소나 인증 정보를 드러내지 않고 저장 실패를 알립니다."""
    return ApiError(503, 'STORAGE_UNAVAILABLE', 'MongoDB 연결 또는 저장 권한을 확인하세요.')


class ProcessingError(Exception):
    """작업 문서에 남길 실패 코드가 정해진 오류입니다."""

    def __init__(self, code):
        self.code = code
        super().__init__(code)


class DuplicateRequest(Exception):
    """저장소에 같은 요청 키가 이미 있습니다."""
