---
name: dev-code
description: Implementa uma fatia mínima de produção para passar nos testes protegidos.
metadata:
  task_role: fix
  hermes:
    category: development
---

# Implementa uma fatia mínima de produção para passar nos testes protegidos

Execute somente esta etapa, sem iniciar outro pipeline. Respeite as permissões do pedido e identifique a revisão avaliada.

Receba ADR, escopo de escrita, testes e evidência RED. Verifique que a base corresponde à falha. Implemente o comportamento geral com menor alteração coesa. Preserve contratos e testes. Se o teste contradizer o requisito, devolva a divergência ao coordenador. Execute testes focais e regressão.

## Entrega

Patch de produção, arquivos, comandos com resultados e riscos restantes. Informe GREEN somente com execução confirmada. Não faça aceite ou publicação.
