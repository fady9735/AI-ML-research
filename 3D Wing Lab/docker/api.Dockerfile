FROM python:3.12-slim-bookworm AS xfoil-build
RUN apt-get update && apt-get install -y --no-install-recommends ca-certificates curl gfortran gcc make libx11-dev && rm -rf /var/lib/apt/lists/*
WORKDIR /build
RUN curl -fsSL https://web.mit.edu/drela/Public/web/xfoil/xfoil6.996.tgz -o xfoil.tgz \
    && echo '0feb71b58070d8514d830fcb0b609a10a11399d362493d7b9bbfb7343dff3f23  xfoil.tgz' | sha256sum -c - \
    && tar -xzf xfoil.tgz
RUN make -C Xfoil/plotlib gfortranDP FFLAGS='-O2 -fdefault-real-8 -std=legacy -fallow-argument-mismatch' \
    && make -C Xfoil/bin -f Makefile_gfortran xfoil \
       FFLAGS='-O2 -fdefault-real-8 -std=legacy -fallow-argument-mismatch' \
       FFLOPT='-O2 -fdefault-real-8 -std=legacy -fallow-argument-mismatch' \
       PLTLIB='-lX11' INSTALLCMD=true

FROM python:3.12-slim-bookworm
RUN apt-get update && apt-get install -y --no-install-recommends libx11-6 libgfortran5 && rm -rf /var/lib/apt/lists/* \
    && useradd --uid 10001 --create-home appuser
COPY --from=xfoil-build /build/Xfoil/bin/xfoil /usr/local/bin/xfoil
WORKDIR /app
COPY pyproject.toml README.md requirements-wing.txt ./
COPY src ./src
COPY website ./website
COPY docs ./docs
COPY ["ML Aero Analysis and User Guide.docx", "./"]
RUN pip install --no-cache-dir '.[website]' -r requirements-wing.txt && mkdir -p /srv/site-data && chown appuser:appuser /srv/site-data
USER appuser
ENV SITE_ENV=production SITE_DATA_DIR=/srv/site-data XFOIL_BIN=/usr/local/bin/xfoil PYTHONUNBUFFERED=1 MPLCONFIGDIR=/srv/site-data/mplconfig OPENMDAO_REPORTS=0 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 LOKY_MAX_CPU_COUNT=1
EXPOSE 8000
CMD ["uvicorn", "website.api:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]
