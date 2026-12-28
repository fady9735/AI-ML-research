"""Readable, searchable reference for the project's quantities and saved records."""
from pathlib import Path
import re
import streamlit as st
from airfoil_ml.interface import theme, brand, hero, stats

st.set_page_config(page_title='Variables explained · Airfoil Lab', page_icon='📖', layout='wide')
theme()
with st.sidebar:
    brand()
    st.caption('THE RESEARCH LIBRARY')
    st.page_link('app.py', label='← Return to the design lab')
hero(reference=True)
stats([('The essentials', '09 topics', 'From geometry to aircraft context'), ('Made to understand', 'Units + examples', 'Plain language, precise definitions'), ('Your reference', 'Search & save', 'Read here or download the guide')])
st.page_link('app.py', label='← Back to Airfoil Research Lab')
text = (Path(__file__).resolve().parents[1] / 'docs/variables-guide.md').read_text()
intro, *parts = text.split('\n## ')
sections = {part.split('\n', 1)[0]: part.split('\n', 1)[1] for part in parts}
st.markdown(intro.split('\n', 1)[1])
query = st.text_input('Search for a term', placeholder='Try CL, camber, Reynolds, RMSE, or geometry_id').strip()
choice = st.selectbox('Choose a topic', ['All topics', *sections])
if query:
    pattern = re.compile(r'(?<!\w)' + re.escape(query) + r'(?!\w)', re.IGNORECASE)
    matches = {title: body for title, body in sections.items() if pattern.search(title + body)}
    st.caption(f'{len(matches)} matching topics. Search covers the whole guide, regardless of the topic selector.')
else:
    matches = sections if choice == 'All topics' else {choice: sections[choice]}
for title, body in matches.items():
    with st.expander(title, expanded=bool(query) or choice != 'All topics'):
        st.markdown(body)
if not matches:
    st.info('No matching topic. Try a shorter term such as drag, alpha, or error.')
st.download_button('Download the full guide (Markdown)', text, 'airfoil-variables-guide.md', mime='text/markdown')
