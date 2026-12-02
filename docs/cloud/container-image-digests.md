# Atualização manual dos digests das imagens

O Dependabot não atualiza imagens referenciadas por `ARG` no Dockerfile e não suporta builds Docker multi-stage. Por isso, revise manualmente os digests de Python, uv e Trivy em cada revisão de segurança ou alerta de vulnerabilidade. [Limitações do Dependabot para Docker](https://docs.github.com/en/code-security/how-tos/secure-your-supply-chain/manage-your-dependency-security/configure-private-registries#limitations-and-workarounds)

Inspecione as tags e use o digest do índice multi-arquitetura quando disponível:

```sh
docker buildx imagetools inspect python:3.12-slim-trixie
docker buildx imagetools inspect ghcr.io/astral-sh/uv:0.12.23
docker buildx imagetools inspect aquasec/trivy:0.77.0
```

Após revisar a versão e os avisos de segurança upstream, atualize os valores `@sha256:` de `PYTHON_IMAGE` e `UV_IMAGE` no `Dockerfile` e a referência da imagem Trivy em `.github/workflows/ci.yml`. Mantenha as tags nos comentários, rode os builds e o CI, e registre a mudança.
