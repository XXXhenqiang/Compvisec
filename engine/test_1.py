from topic import TopicClassifier
tc = TopicClassifier()
result = tc.classify('I have been experiencing severe chest pain and my doctor thinks it might be angina')
print(f'Topic: {result.label}, Confidence: {result.confidence}')