import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from decision_router import router


class Stub:
    def __init__(self):
        self.calls = []
        self.confidence = 0.98
        self.fail = None
        self.first_label = None

    def decide(self, model, state, questions):
        self.calls.append((model, state, questions))
        if self.fail == model:
            raise router.ProviderError('timeout')
        qid, question = next(iter(questions.items()))
        if question['type'] == 'score':
            return {qid: {'type': 'score', 'score': 1.8, 'confidence': self.confidence}}
        if question['type'] == 'noul':
            return {qid: {'type': 'noul', 'noul': 0.9}}
        return {qid: {'type': 'choice', 'choice': self.first_label or next(iter(question['criteria'])), 'confidence': self.confidence}}

    def embed(self, texts, *, query=False):
        self.calls.append(('embed', list(texts), query))
        return [[1.0, 0.0] for _ in texts]

    def rerank(self, query, documents):
        self.calls.append(('rerank', query, list(documents)))
        if self.fail == 'rerank':
            raise router.ProviderError('timeout')
        return list(reversed(range(len(documents))))


class Routing(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.config = Path(self.tmp.name) / 'config.json'
        self.env = patch.dict(os.environ, {'AVDR_CONFIG': str(self.config), 'AVDR_STATE_DIR': self.tmp.name,
                                          'BIZROUTER_API_KEY':'unit-test'}, clear=False)
        self.env.start()
        self.addCleanup(self.env.stop)
        self.client = Stub()

    def run_route(self, prompt):
        with patch.object(router, 'Client', return_value=self.client):
            return router.route(prompt)

    def test_ordinary_prompt_calls_jev_and_does_not_forward_raw_private_text(self):
        prompt = 'SaffronRoadPerson 홍길동의 전용 엔진에 대한 공지문 초안 작성해줘'
        result = self.run_route(prompt)
        self.assertFalse(result.failed)
        self.assertEqual(self.client.calls[0][0], 'typesafe/jev-latest')
        self.assertNotIn('SaffronRoadPerson', repr(self.client.calls))
        self.assertNotIn('홍길동', repr(self.client.calls))

    def test_same_text_as_new_submission_still_calls_the_model(self):
        for _ in range(2):
            self.run_route('Hello')
        self.assertEqual([item[0] for item in self.client.calls], ['typesafe/jev-latest'] * 2)

    def test_building_search_software_does_not_run_a_catalog_search(self):
        self.run_route('검색 API를 구현하고 이 코드의 버그를 찾아줘')
        self.assertEqual(self.client.calls[0][0], 'typesafe/jev-latest')

    def test_excerpt_stays_local_until_user_enables_the_feature(self):
        self.run_route('classify <route-input>unpublished internal phrase</route-input>')
        self.assertNotIn('unpublished internal phrase', repr(self.client.calls))

    def test_low_confidence_same_question_then_gemini_or_partial_failure(self):
        self.client.confidence = .5
        self.client.fail = 'google/gemini-decision-1'
        result = self.run_route('write an announcement')
        self.assertTrue(result.failed)
        self.assertEqual([c[0] for c in self.client.calls], ['typesafe/jev-latest', self.client.fail])
        self.assertEqual(self.client.calls[0][1:], self.client.calls[1][1:])
        self.assertIn('jev', result.message.lower())

    def test_wiz_native_choice_with_configured_taxonomy(self):
        self.config.write_text(json.dumps({'allow_selected_text': True, 'labels': {'shipping':'Delivery questions','other':'Other'}}), encoding='utf-8')
        result = self.run_route('저비용 태깅 <route-input>배송은 언제 도착해요?</route-input>')
        model, state, questions = self.client.calls[0]
        self.assertEqual(model, 'bizrouter/wiz')
        self.assertIn('배송', state)
        self.assertIn('shipping', next(iter(questions.values()))['criteria'])
        self.assertFalse(result.failed)

    def test_budget_tagging_without_defined_labels_falls_back_to_ordinary_routing(self):
        result = self.run_route('저비용 태깅으로 처리해 줘')
        self.assertEqual(self.client.calls[0][0], 'typesafe/jev-latest')
        self.assertIn('labels', result.message)

    def test_payload_words_do_not_change_the_tagging_contract(self):
        self.config.write_text(json.dumps({'allow_selected_text': True, 'labels': {'billing':'Billing','other':'Other'}}), encoding='utf-8')
        self.run_route('budget tagging <route-input>How do I find my credit score? yes/no</route-input>')
        model, _, questions = self.client.calls[0]
        self.assertEqual(model, 'bizrouter/wiz')
        self.assertEqual(questions['label']['type'], 'choice')

    def test_catalog_can_be_warmed_without_counting_as_a_user_query(self):
        from decision_router import catalog
        records = catalog.entries({'catalog': [{'name': 'calendar.list', 'description': 'Calendar search'}]})
        catalog.document_vectors(self.client, records, size=2)
        self.assertEqual([c[2] for c in self.client.calls], [False])
        names = catalog.candidates(self.client, 'calendar', records)
        self.assertEqual(names, ['calendar.list'])
        self.assertEqual([c[2] for c in self.client.calls], [False, True])

    def test_private_content_in_selected_excerpt_is_not_transmitted(self):
        self.config.write_text('{"allow_selected_text":true}', encoding='utf-8')
        result = self.run_route('review <route-input>user@example.com</route-input>')
        self.assertFalse(result.failed)
        self.assertNotIn('example.com', repr(self.client.calls))

    def test_query_and_changed_definitions_use_cache_but_query_is_always_sent(self):
        cat = [{'name': 'orders.get', 'description': 'Look up an order'}, {'name':'calendar.list','description':'Search meetings'}]
        self.config.write_text(json.dumps({'catalog': cat}), encoding='utf-8')
        for _ in range(2):
            self.run_route('내일 오전 회의 일정을 찾아 줘')
        doc_calls = [c for c in self.client.calls if c[0] == 'embed' and not c[2]]
        self.assertEqual(len(doc_calls), 1)
        self.assertEqual(len([c for c in self.client.calls if c[0] == 'embed' and c[2]]), 2)
        self.assertEqual(len([c for c in self.client.calls if c[0] == 'rerank']), 2)
        cat[0]['description'] = 'Look up open orders'
        self.config.write_text(json.dumps({'catalog': cat}), encoding='utf-8')
        self.run_route('Find a tool to search orders')
        self.assertEqual(len([c for c in self.client.calls if c[0] == 'embed' and not c[2]][-1][1]), 1)

    def test_rerank_only_and_partial_search_failure(self):
        self.config.write_text(json.dumps({'catalog':[{'name':'tool.a','description':'First'},{'name':'tool.b','description':'Second'}]}), encoding='utf-8')
        result = self.run_route('도구 후보 재정렬 tool.a tool.b')
        self.assertEqual([c[0] for c in self.client.calls], ['rerank'])
        self.assertIn('tool.b', result.message)
        self.assertIn('bizrouter/opentoolsearch-rerank-0.6b', result.message)
        self.assertNotIn('bizrouter/opentoolsearch-embed-0.6b', result.message)
        self.client.fail = 'rerank'
        partial = self.run_route('Find a tool for this job')
        self.assertTrue(partial.failed)
        self.assertIn('tool.a', partial.message)
        self.assertIn('bizrouter/opentoolsearch-embed-0.6b', partial.message)

    def test_typed_judgment_uses_native_question(self):
        self.config.write_text('{"allow_selected_text":true}', encoding='utf-8')
        self.run_route('예/아니오 <route-input>The order explicitly says takeaway.</route-input>')
        self.assertEqual(next(iter(self.client.calls[0][2].values()))['type'], 'noul')
        self.run_route('명확도 점수 <route-input>One large latte for pickup.</route-input>')
        self.assertEqual(next(iter(self.client.calls[-1][2].values()))['type'], 'score')

    def test_missing_keys_fail_open_without_exception(self):
        with patch.dict(os.environ, {'TYPESAFE_API_KEY':'','BIZROUTER_API_KEY':''}):
            outcome = router.route('안녕하세요')
            self.assertTrue(outcome.failed)
            self.assertIn('typesafe/jev-latest', outcome.message)


if __name__ == '__main__':
    unittest.main()
