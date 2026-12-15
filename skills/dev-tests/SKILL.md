---
name: dev-tests
description: Cria testes de comportamento e demonstra a etapa RED antes de implementar.
metadata:
  task_role: test_generation
  hermes:
    category: development
---

# Cria testes de comportamento e demonstra a etapa RED antes de implementar

Execute somente esta etapa, sem iniciar outro pipeline. Respeite as permissões do pedido e identifique a revisão avaliada.

Receba base, critérios e interfaces previstas. Confirme o baseline. Edite apenas testes autorizados. Cubra sucesso, limites e falhas com dados determinísticos. Execute contra a base sem implementação. Diferencie falha comportamental esperada de erro ambiental, coleta quebrada ou comportamento já entregue. Não force falha artificial.

## Entrega

Por critério devolva test com identificador, red com evidência sanitizada, comando, saída esperada e observada, além do patch dos testes. Sem RED válido indique o impedimento.
