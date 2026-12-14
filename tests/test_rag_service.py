import json
from backend.core.config import PROCESSED_DATA_DIR
from backend.services.rag.retrieval import retrieve_evidence
from backend.services.rag.context import build_context
from backend.services.rag.generation import get_prompt
from backend.services.rag.validators import parse_saved_gemini_response, validate_rag_response_v3, render_rag_response_v2
from backend.services.rag_service import run_rag
from langchain_core.messages import AIMessage

class FakeGenerator:
    def invoke(self, inputs):
        return AIMessage(content=json.dumps(dict(status='answered', answer='테스트 응답', citations=['S1'], limitations=[]), ensure_ascii=False))

def test_rag_service():
    folder = PROCESSED_DATA_DIR / 'rag' / 'generation' / 'evaluation'
    original = [json.loads(line) for line in (folder/'test_generation_results.jsonl').read_text(encoding='utf-8-sig').splitlines() if line.strip()]
    improved = {r['query_id']:r for r in (json.loads(line) for line in (folder/'full_offline_revalidation.jsonl').read_text(encoding='utf-8-sig').splitlines() if line.strip())}
    assert len(original)==len(improved)==70
    assert len({r['query_id'] for r in original})==70
    rank_pass = context_pass = validator_pass = 0
    for record in original:
        ret = retrieve_evidence(record['question'])
        ids = [i['parent_document_id'] for i in ret['results']]
        assert ids == record['retrieved_parent_ids'], f"Ranking mismatch: {record['query_id']}"
        rank_pass += 1
        ctx = build_context(ret)
        assert list(ctx['source_registry']) == list(record['source_registry']), record['query_id']
        for sid, entry in ctx['source_registry'].items():
            old = record['source_registry'][sid]
            for key in ('parent_document_id','matched_chunk_id','content','source'):
                assert entry[key] == old[key], (record['query_id'], key)
        assert ctx['context_characters'] == record['context_characters']
        context_pass += 1
        expected = improved[record['query_id']]
        if record['api_called']:
            parsed = parse_saved_gemini_response(record['raw_content'])
            checked = validate_rag_response_v3(parsed, ctx['source_registry'])
            assert checked['validation_passed'] == expected['validation_passed'], record['query_id']
            if checked['validation_passed']:
                response = render_rag_response_v2(checked)
                for key in ('status','answer','citations'):
                    assert response[key] == expected[key], (record['query_id'], key)
        else:
            assert not ctx['source_registry']
            assert expected['status']=='insufficient_evidence'
        validator_pass += 1
    print('Retrieval Ranking Match:', rank_pass, '/ 70')
    print('Context Match:', context_pass, '/ 70')
    print('Offline Validator Match:', validator_pass, '/ 70')
    prompt = get_prompt()
    assert set(prompt.input_variables)=={'question','context','included_documents','omitted_documents'}
    sample = next(r for r in original if r['source_registry'])
    result = run_rag(sample['question'], generator=FakeGenerator())
    assert result['status']=='answered' and result['validation_passed'] and not result['api_called']
    assert result['sources'][0]['source_id']=='S1'
    json.dumps(result, ensure_ascii=False, allow_nan=False)
    print('Mock Generation Integration: PASS')
    print('RAG SERVICE OFFLINE VALIDATION: PASS')

if __name__=='__main__':
    test_rag_service()
