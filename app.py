"""Local launcher for the Model performance page (not part of the team's shared app)."""
import os
import sys

sys.path.insert(0, r'C:\Users\ADMIN\AppData\Local\Temp\opencode\pydeps')
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import streamlit as st
from views.model_page import render

st.set_page_config(page_title='Model performance', page_icon='📉', layout='wide')
render()
