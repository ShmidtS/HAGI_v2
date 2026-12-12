#!/usr/bin/env python3
"""Реестр представлений: слой подключения встроенных и изобретённых конструкций.

Что даёт файл:
- Протокол Representation: единый интерфейс для встроенных и изобретённых решателей
  (supports_task / probe_potential / synthesize).
- Протокол Artifact: интерфейс результата синтеза (eval / supports / bits /
  verify_contract / to_dict / emit_python) — то, что потребляют Expert, rewrite.py,
  mdl.py и execute.py.
- REPR_REGISTRY: идентификатор -> Representation. Выражение Expr получает
  передающую операцию "construct" через construct_eval: если операция не входит в
  лестницу if-elif в core.py, вычисление уходит сюда, в реестр.
- Проверка контракта: проход по всей области + запись и чтение через JSON +
  обязательный отказ (ABSTAIN) вне сертифицированной области.

Честное ограничение: артефакт конструкции точен только на своей сертифицированной
области; вне её вызов бросает ошибку и никогда не угадывает.

Вторая часть — переификация: превращение изобретённой операции в именованный
оператор реестра REIFIED_OPS (hagi.core) с проверкой области в момент вызова,
а также сохранение и восстановление этих операторов с контрольной меткой.
"""
from __future__ import annotations  # отложенное вычисление аннотаций типов

from typing import Any, Callable, Protocol, Sequence, runtime_checkable  # типы для аннотаций и проверяемые протоколы

# --------------------------------------------------------------------------
# Протоколы
# --------------------------------------------------------------------------

@runtime_checkable  # протокол можно проверять выражением isinstance
class Artifact(Protocol):
    """Результат синтеза представления: вычислимая и сериализуемая конструкция."""

    def eval(self, xs: Sequence[int],  # вычислить значение на входе xs
             env: dict | None = None) -> int: ...  # env — среда имён; возвращает целое значение
    def supports(self, xs: Sequence[int]) -> bool: ...  # True, если вход xs лежит в сертифицированной области
    def bits(self, expert_index: dict | None = None) -> int: ...  # длина описания в битах (expert_index — индекс экспертов для ссылок)
    def verify_contract(self, oracle_or_domain: Any) -> Any: ...  # проверка контракта по учителю или области
    def to_dict(self) -> dict[str, Any]: ...  # словарь без объектов, пригодный для JSON
    def emit_python(self, fn_name: str, env: dict | None = None) -> str: ...  # текст функции на Python с именем fn_name


@runtime_checkable  # протокол можно проверять выражением isinstance
class Representation(Protocol):
    """Представление: решатель, подключаемый через реестр."""

    id: str  # уникальный идентификатор
    origin: str            # происхождение: "builtin" (встроенное), "invented" (изобретённое) или "ood_recovered"
    meta_bits: int         # честная длина описания самой конструкции в битах

    def supports_task(self, profile: dict) -> bool: ...  # годится ли представление для задачи с профилем profile
    def probe_potential(self, obs: dict) -> float: ...  # оценка потенциальной пользы по наблюдениям obs
    def synthesize(self, obs: dict, budget: float,  # синтезировать артефакт по наблюдениям obs
                   ledger: Any) -> Artifact | None: ...  # в рамках бюджета budget и журнала ledger; None, если не вышло


# --------------------------------------------------------------------------
# Реестр
# --------------------------------------------------------------------------

REPR_REGISTRY: dict[str, Representation] = {}  # реестр представлений: идентификатор -> объект Representation

CONSTRUCT_OP = "construct"  # имя операции узла Expr, ссылающейся на конструкцию реестра


def register(repr_obj: Representation) -> None:
    """Добавить представление repr_obj в реестр; повтор идентификатора — ошибка."""
    if repr_obj.id in REPR_REGISTRY:  # идентификатор уже занят
        raise ValueError(f"duplicate representation id: {repr_obj.id}")  # ошибка: представление с таким идентификатором уже есть
    REPR_REGISTRY[repr_obj.id] = repr_obj  # записать представление по своему идентификатору


def get(repr_id: str) -> Representation:
    """Вернуть представление реестра по идентификатору repr_id (нет такого — KeyError)."""
    return REPR_REGISTRY[repr_id]  # выборка из словаря реестра


# --------------------------------------------------------------------------
# Передача операции construct выражения Expr (вызывается из core через construct_eval)
# --------------------------------------------------------------------------

def construct_eval(value: Any, xs: Sequence[int],  # значение узла, вход
                   env: dict | None = None) -> int:  # среда имён
    """Вычислить узел construct: value = {"repr_id": ..., "artifact": ...}.

    Вне сертифицированной области артефакта бросает ValueError."""
    if not isinstance(value, dict) or "artifact" not in value:  # value не словарь или в нём нет ключа "artifact"
        raise ValueError("construct node missing artifact payload")  # ошибка: у узла нет полезной нагрузки-артефакта
    art = value["artifact"]  # артефакт конструкции
    if not art.supports(xs):  # вход xs вне сертифицированной области артефакта
        raise ValueError(f"construct {value.get('repr_id')} outside certified support")  # ошибка: конструкция вне сертифицированной области
    return int(art.eval(xs, env))  # значение артефакта на xs в среде env, приведённое к целому


def construct_bits(value: Any,  # значение узла construct
                   expert_index: dict | None = None) -> int:  # индекс экспертов для ссылок
    """Число бит, которое узел construct добавляет к длине описания: биты его артефакта."""
    art = value.get("artifact")  # артефакт конструкции (None, если ключа нет)
    if art is None:  # артефакта нет
        raise ValueError("construct node missing artifact payload")  # ошибка: у узла нет полезной нагрузки-артефакта
    return int(art.bits(expert_index))  # длина описания артефакта в битах


# --------------------------------------------------------------------------
# Сериализация артефактов: восстановление через реестр фабрик
# --------------------------------------------------------------------------

ARTIFACT_FACTORIES: dict[str, Callable[[dict], Any]] = {}  # фабрики артефактов: идентификатор представления -> функция словарь -> артефакт


def artifact_to_payload(value: dict) -> dict:
    """Значение узла construct -> словарь для JSON: идентификатор представления и словарь артефакта."""
    art = value["artifact"]  # артефакт конструкции
    payload = art.to_dict()  # артефакт в виде словаря
    return {"repr_id": value.get("repr_id"), "artifact": payload}  # полезная нагрузка: идентификатор и словарь артефакта


def artifact_from_payload(payload: dict) -> dict:
    """Словарь из JSON -> значение узла construct: артефакт восстанавливается фабрикой его представления.

    Фабрики для такого идентификатора нет — ValueError."""
    rid = payload["repr_id"]  # идентификатор представления rid
    factory = ARTIFACT_FACTORIES.get(rid)  # его фабрика (None, если не зарегистрирована)
    if factory is None:  # фабрика не найдена
        raise ValueError(f"no artifact factory for repr {rid}")  # ошибка: нет фабрики артефактов для представления rid
    return {"repr_id": rid, "artifact": factory(payload["artifact"])}  # значение узла: артефакт = фабрика(словарь артефакта)


# Вспомогательные функции узлов construct для Expr (вызываются из core в to_dict/from_dict)

def construct_to_dict_safe(value: dict) -> dict:
    """Сериализовать значение узла construct: то же, что artifact_to_payload."""
    return artifact_to_payload(value)  # полезная нагрузка для JSON


def construct_from_dict_safe(payload: dict) -> dict:
    """Восстановить значение узла construct: то же, что artifact_from_payload."""
    return artifact_from_payload(payload)  # значение узла с восстановленным артефактом


# ============================================================
# ПЕРЕИФИКАЦИЯ: регистрация изобретённых операций
# ============================================================

from hagi.core import REIFIED_OPS  # реестр макрооператоров выражений Expr
from hagi.invent.invention import ConstructBlueprint  # чертёж изобретённой конструкции
REIFIED_OP_COST_BITS = 12  # длина описания одного переифицированного оператора в битах
def _normalize_domain(domain: Any, arity: int):
    """Сертифицированная область как неизменяемое множество кортежей с проверкой арности.

    Каждая точка domain превращается в кортеж целых (кортеж или список — по элементам,
    одиночное значение — кортеж из одного). Число элементов обязано равняться arity.
    Возвращает frozenset; при domain = None — None."""
    if domain is None:  # область не задана
        return None  # вернуть None — проверки области не будет
    support = set()  # пустое множество точек
    for point in domain:  # по точкам области
        key = tuple((int(v) for v in point)) if isinstance(point, (tuple, list)) else (int(point),)  # ключ-кортеж: (int(v) по элементам) для кортежа или списка, иначе (int(point),)
        if len(key) != arity:  # длина ключа не равна арности
            raise ValueError(f'domain point {point!r} has arity {len(key)}, expected {arity}')  # ошибка: у точки неверная арность
        support.add(key)  # добавить ключ в множество
    return frozenset(support)  # вернуть неизменяемое множество точек
def reify_construct(bp: ConstructBlueprint, name: str, fn: Callable[..., int], arity: int=1, domain: Any=None) -> str:
    """Зарегистрировать функцию fn как оператор 'reified:<name>' и вернуть имя оператора.

    bp — чертёж конструкции; name — имя; fn(*vals) -> int — чистая сертифицированная
    функция (её проверяет гейт переноса до этого вызова); arity — число аргументов;
    domain — сертифицированная область (множество точек). Область проверяется при
    каждом вызове: аргументы вне области бросают ValueError, а не молча дают число,
    на которое сертификат не распространяется."""
    op_name = f'reified:{name}'  # имя оператора: 'reified:' + name
    if op_name in REIFIED_OPS:  # оператор с таким именем уже зарегистрирован
        raise ValueError(f'reified op already exists: {op_name}')  # ошибка: повторная регистрация
    support = _normalize_domain(domain, arity)  # сертифицированная область как frozenset (или None)

    def _wrapped(*vals: int) -> int:  # обёртка: проверяет арность и область, затем вызывает fn
        if len(vals) != arity:  # число аргументов не равно арности
            raise ValueError(f'{op_name} expects {arity} args, got {len(vals)}')  # ошибка: неверное число аргументов
        key = tuple((int(v) for v in vals))  # ключ вызова: кортеж аргументов, приведённых к целым
        if support is not None and key not in support:  # область задана и ключ вне её
            raise ValueError(f'{op_name} outside certified support: {key}')  # ошибка: вызов вне сертифицированной области
        return int(fn(*key))  # результат int(fn(ключ)) — приведение к целому
    _wrapped.__name__ = op_name  # имя обёртки — имя оператора
    import inspect  # доступ к исходному тексту функции (локальный импорт)
    try:  # исходник получить не всегда возможно
        _candidate = inspect.getsource(fn).strip()  # исходный текст fn без крайних пробелов
        _source = _candidate if _candidate.startswith('def ') else None  # взять текст, только если он начинается с 'def ' (функция, а не лямбда), иначе None
    except (OSError, TypeError):  # исходник недоступен
        _source = None  # исходного текста нет
    _wrapped.reified_meta = {'op': op_name, 'arity': arity, 'meta_bits': REIFIED_OP_COST_BITS, 'origin': bp.q_name if hasattr(bp, 'q_name') else 'invented', 'domain': sorted(domain) if domain is not None else None, 'source': _source}  # метаданные: имя, арность, 12 бит, происхождение (имя фактора q_name у чертежа, иначе 'invented'), отсортированная область (или None), исходный текст (или None)
    REIFIED_OPS[op_name] = _wrapped  # внести обёртку в реестр макрооператоров
    return op_name  # вернуть имя оператора