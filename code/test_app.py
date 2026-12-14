from streamlit.testing.v1 import AppTest
import sys
for d in ('out_full', 'out_s2'):
    sys.argv = ['app.py', '--results', d]
    at = AppTest.from_file('app.py', default_timeout=120).run()
    print(d, 'exceptions:', [e.value for e in at.exception], 'errors:', [e.value for e in at.error])
    print('  metrics:', [(m.label, m.value) for m in at.metric][:4], 'tables:', len(at.dataframe))
    at.select_slider[0].set_value('0.9').run(); print('  after slider:', [e.value for e in at.exception])
