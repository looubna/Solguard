# Engine: FastAPI (heat risk, WebODM connector) + QGIS 4.2 with UMEP for processing 3.0 (SOLWEIG), headless.
FROM mambaorg/micromamba:2.0.5

USER root
RUN apt-get update && apt-get install -y --no-install-recommends \
        libgl1 libegl1 libxkbcommon0 libfontconfig1 libdbus-1-3 libglib2.0-0 unzip curl ca-certificates \
    && rm -rf /var/lib/apt/lists/* \
    && mkdir -p /opt/qgis-plugins /data /app && chown -R $MAMBA_USER:$MAMBA_USER /opt/qgis-plugins /data /app
USER $MAMBA_USER

# QGIS in its own env (as on the Mac), the engine in another
COPY --chown=$MAMBA_USER:$MAMBA_USER docker/engine/qgis-umep.yml /tmp/qgis-umep.yml
RUN micromamba create -y -f /tmp/qgis-umep.yml \
    && micromamba create -y -n engine -c conda-forge python=3.11 pip \
    && micromamba clean -a -y
COPY --chown=$MAMBA_USER:$MAMBA_USER engine/requirements.txt /tmp/requirements.txt
# CPU-only PyTorch (the cloud machines have no GPU; the default Linux wheel adds several GB of CUDA), then the rest
RUN micromamba run -n engine pip install --no-cache-dir torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu \
    && micromamba run -n engine pip install --no-cache-dir -r /tmp/requirements.txt

# UMEP for processing 3.0 from plugins.qgis.org, patched like the local install (tools/patch_umep.py)
ENV QGIS_ENV=/opt/conda/envs/qgis-umep QGIS_USER_PLUGINS=/opt/qgis-plugins \
    UMEP_PLUGIN_DIR=/opt/qgis-plugins/processing_umep HEATSIM_DATA=/data
# plugins.qgis.org sometimes answers with a page instead of the zip: retry, and only unzip a valid archive
RUN for i in 1 2 3 4 5; do \
      curl -sSL -o /tmp/umep.zip https://plugins.qgis.org/plugins/processing_umep/version/3.0/download/ \
        && unzip -tq /tmp/umep.zip >/dev/null 2>&1 && break; \
      echo "UMEP download not a zip (try $i), retrying"; sleep 30; \
    done \
    && unzip -q /tmp/umep.zip -d /opt/qgis-plugins && rm /tmp/umep.zip
COPY --chown=$MAMBA_USER:$MAMBA_USER tools/patch_umep.py /app/tools/patch_umep.py
RUN micromamba run -n engine python /app/tools/patch_umep.py

COPY --chown=$MAMBA_USER:$MAMBA_USER engine /app/engine
# the engine's data folder is the shared volume (/data): logins, job queue, trained models, budgets, the same for every copy
RUN rm -rf /app/engine/data && ln -s /data /app/engine/data
COPY --chown=$MAMBA_USER:$MAMBA_USER docs/validation /app/docs/validation
WORKDIR /app/engine
# fail the build (not the deployment) if a library the engine needs is missing
RUN mkdir -p /tmp/smoke && HEATSIM_DATA=/tmp/smoke micromamba run -n engine python -c "import heatsim.api, heatsim.worker, heatsim.scheduler, simsettings.mission"
EXPOSE 8000
CMD ["micromamba", "run", "-n", "engine", "uvicorn", "heatsim.api:app", "--host", "0.0.0.0", "--port", "8000"]
