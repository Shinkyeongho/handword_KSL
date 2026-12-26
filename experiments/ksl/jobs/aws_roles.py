"""로컬에서 만든 명령을 SSH 터널 너머의 시안 DB로 실행하기 위한 역할별 인자입니다."""
import os
from pathlib import Path
from urllib.parse import quote

PREFIX = 'ksl.aws.video.recognition'
JOB_DATABASE = 'ksl_demo_video_jobs_aws_v1'
STATS_DATABASE = 'ksl_demo_video_stream_stats_aws_v1'
PORT = '8771'
URI_VARIABLE = 'KSL_MONGODB_URI'
SAMPLE_VIDEO = 'recordings/webcam_20261105_151643_813679.mp4'


class AwsProject:
    """실습 폴더 하나에서 실행할 스크립트와 결과 위치를 정합니다."""

    def __init__(self, root):
        self.root = root
        self.packages = root / '02_파이프라인'
        self.data = root / '04_데이터'
        self.runtime = root / 'aws_pipeline_runtime_v1'
        self.jobs = self.packages / 'video_jobs_v0.1_20261109'

    def _job_command(self, role):
        return self.jobs / 'video_job_pipeline.py', [
            role, *COMMON, '--database', JOB_DATABASE, '--port', PORT,
            '--storage', self.runtime / 'storage', '--results', self.runtime / 'processing_results']

    def _spark(self, role):
        return self.packages / 'video_spark_stats_v0.1_20261109/spark_video_stats.py', [
            *COMMON, '--database', STATS_DATABASE, '--checkpoint', self.runtime / 'spark_checkpoint']

    def _test_words(self, role):
        return self.packages / 'video_word_checks_v0.1_20261109/test_video_word_cases.py', [
            *COMMON, '--stats-database', STATS_DATABASE, '--port', PORT, '--jobs-dir', self.jobs, '--case', 'all',
            '--recordings', self.data / 'recordings']

    def _test_spark(self, role):
        return self.packages / 'video_spark_stats_v0.1_20261109/test_video_spark_stats.py', [
            *COMMON, '--stats-database', STATS_DATABASE, '--port', PORT, '--jobs-dir', self.jobs,
            '--video', self.data / SAMPLE_VIDEO]

    def _test_jobs(self, role):
        return self.jobs / 'test_video_jobs.py', [
            *COMMON, '--database', JOB_DATABASE, '--port', PORT, '--video', self.data / SAMPLE_VIDEO]

    def command(self, role):
        """(실행할 스크립트, 인자 목록)입니다."""
        script, arguments = ROLES[role](self, role)
        return script, [str(value) for value in arguments]


COMMON = ('--broker', '127.0.0.1:19092', '--prefix', PREFIX)
ROLES = {'init': AwsProject._job_command, 'api': AwsProject._job_command, 'worker': AwsProject._job_command,
         'spark': AwsProject._spark, 'test-jobs': AwsProject._test_jobs, 'test-spark': AwsProject._test_spark,
         'test-words': AwsProject._test_words}


def child_environment(role, ask_password):
    """자식 프로세스에만 넘길 환경 변수입니다. 지금 터미널의 DB 설정은 바꾸지 않습니다."""
    environment = {name: value for name, value in os.environ.items() if name != URI_VARIABLE}
    if role != 'init':
        password = quote(ask_password('ksl_pipeline 비밀번호 (저장하지 않음): '), safe='')
        environment[URI_VARIABLE] = (f'mongodb://ksl_pipeline:{password}@127.0.0.1:27018/'
                                     '?authSource=admin&directConnection=true')
    return environment


def default_project():
    return Path.home() / 'Desktop/sign-language-practice'
