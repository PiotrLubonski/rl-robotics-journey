# Obraz do testów projektu rl_journey (tydzień 11)
FROM python:3.12-slim-trixie

# uv: kopiujemy gotowy program z oficjalnego obrazu uv (ta sama wersja co na Macu)
COPY --from=ghcr.io/astral-sh/uv:0.13.13 /uv /uvx /bin/

WORKDIR /app

# 1) najpierw sama lista paczek: zmienia się rzadko, więc zwykle bierzemy ją z pamięci
COPY pyproject.toml uv.lock .python-version ./
RUN uv sync --frozen --no-install-project

# 2) potem cały kod: zmienia się często, a paczki są już zainstalowane warstwę niżej
COPY . .
RUN uv sync --frozen

CMD ["uv", "run","--no-sync", "pytest"]
