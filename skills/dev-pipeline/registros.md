# Registros de uma entrega

Contrato local proposto, complementar aos registros nativos do PRecog. O host mantém uma pasta protegida por execução com quatro arquivos. O executor não deve poder reescrever os registros de validação. Use apenas referências a evidências sanitizadas e acessíveis ao avaliador.

- `plan.json` contém request_id, base_sha, projeto executivo, ADR, fatias e criteria. Exemplo mínimo do mapeamento de critérios abaixo.
- `candidate.patch` é o patch integral validado contra base_sha.
- `host.json` é produzido pelo coordenador a partir de resultados confiáveis. Use famílias canônicas obtidas da telemetria de todas as chamadas relevantes. O mesmo modelo servido por dois provedores conta como uma família. Se não puder resolver algum modelo, deixe o gate pendente. Marque qa como approved somente após o gate confiável aceitar o relatório e seus riscos.
- `po.json` vem do avaliador de produto. Guarde a identidade e a autoridade do avaliador no registro de origem.

Exemplo de plan.json abreviado

```json
{"request_id":"r1","base_sha":"revisão inicial","criteria":{"CA-01":"Dado um cliente sem projeto, quando enviar pedido válido, então a resposta mantém o contrato atual."}}
```

Exemplo de host.json

```json
{
  "request_id":"r1","plan_sha256":"hash do plano","patch_sha256":"hash do patch",
  "baseline":true,"green":true,"checks":true,
  "dev_families":["qwen"],"qa_families":["kimi"],"qa_isolated":true,"qa":"approved",
  "criteria":{"CA-01":{"test":"test_without_project","red":"logs/red#CA-01"}}
}
```

Exemplo de po.json

```json
{
  "request_id":"r1","plan_sha256":"hash do plano","patch_sha256":"hash do patch",
  "criteria":{"CA-01":{"accepted":true,"demo":"demo/sem-projeto.md"}}
}
```

Cada avaliador calcula os hashes SHA-256 hexadecimais dos bytes que avaliou. Execute a partir da pasta da skill com Python 3.11 ou superior.

```sh
python3 scripts/check_delivery.py /caminho/da/execucao
```

Saída 1 bloqueia por inconsistência ou falta de dados. Saída 0 indica consistência dos campos verificados. O script não executa testes, autentica autores, confere conteúdo das evidências nem autoriza publicação.
