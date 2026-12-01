# Diagrama — Copilot de Suporte na AWS

```mermaid
flowchart LR
    user([Cliente / sistema de chamados]) -->|HTTPS| waf[AWS WAF]
    waf --> alb[Application Load Balancer<br/>TLS - ACM]

    subgraph vpc[VPC — sub-redes privadas em 2 AZs]
        alb --> ecs[ECS Fargate<br/>serviço support-copilot-api<br/>2..N tarefas, autoscaling]
        ecs -->|lê no início| s3m[(S3<br/>modelos, índice FAISS,<br/>manuais em PDF)]
        mlflow[MLflow tracking server<br/>ECS Fargate] --> rds[(RDS PostgreSQL<br/>backend do MLflow)]
        mlflow --> s3a[(S3<br/>artefatos do MLflow<br/>e relatórios Evidently)]
        job[Job agendado<br/>EventBridge + ECS task<br/>drift Evidently] --> s3a
    end

    ecs -->|segredo no start| sm[Secrets Manager<br/>GOOGLE_API_KEY]
    ecs -->|texto já mascarado<br/>VPC endpoint / NAT| llm[[API do LLM<br/>Gemini ou OpenAI]]
    ecs --> cw[CloudWatch<br/>logs só com códigos,<br/>métricas, alarmes]

    subgraph cicd[CI/CD]
        gh[GitHub Actions<br/>ruff + pytest + build] -->|OIDC| ecr[(Amazon ECR<br/>imagem versionada)]
    end
    ecr -->|deploy rolling / blue-green| ecs
```
