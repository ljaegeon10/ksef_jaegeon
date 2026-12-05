# -*- coding: utf-8 -*-
"""한국어 대화 비식별화 도구. 설치하면 kodeid 라는 이름으로 쓴다 (pyproject.toml).

    from kodeid import Deidentifier
    d = Deidentifier.from_file("m8.kodeid")
"""
__version__ = "1.0.0"


def __getattr__(name):  # torch 를 쓰지 않는 도구(정규표현식 확인 등)가 느려지지 않게, 쓸 때 불러온다
    if name == "Deidentifier":
        from .deid_api import Deidentifier
        return Deidentifier
    raise AttributeError(name)
