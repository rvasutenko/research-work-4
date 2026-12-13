"""Исключения VK API."""

# Коды ошибок, после которых имеет смысл повторить запрос (частотные ограничения).
RATE_LIMIT_CODES = (6, 9, 29)

# Коды ошибок, означающие «доступ закрыт / удалено / приватно» — не повторяем, пропускаем.
SKIP_CODES = (15, 18, 30, 200, 203)


class VkError(Exception):
    """Базовая ошибка VK-адаптера."""


class VkApiError(VkError):
    """Ошибка, возвращённая API: ``error_code`` и ``error_msg``."""

    def __init__(self, code: int, message: str) -> None:
        self.code = code
        self.message = message
        super().__init__(f"VK API error {code}: {message}")

    @property
    def is_rate_limit(self) -> bool:
        """Ошибка частотного ограничения (можно повторить)."""
        return self.code in RATE_LIMIT_CODES

    @property
    def is_skip(self) -> bool:
        """Ошибка доступа/удаления (публикация недоступна, повторять бесполезно)."""
        return self.code in SKIP_CODES
