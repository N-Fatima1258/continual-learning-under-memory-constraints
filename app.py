from pathlib import Path
import streamlit as st
import numpy as np
import pandas as pd
from PIL import Image,ImageOps
from inference import scores
root=Path(__file__).parent
st.set_page_config(page_title="Continual Learning Lab",layout="wide")
tab,models=st.tabs(["Research dashboard","Test the 32 models"])
with tab:
    st.iframe(root/'Continual_Learning_Lab.html',height=1450)
with models:
    st.title('Test the final models')
    st.write('Each saved model uses seed 42. Compare eight strategies on one input. The dashboard reports three-seed means.')
    ds=st.selectbox('Dataset',['MNIST','FashionMNIST'])
    arch=st.radio('Architecture',['CNN','MLP'],horizontal=True)
    labels=list('0123456789') if ds=='MNIST' else ['T-shirt/top','Trouser','Pullover','Dress','Coat','Sandal','Shirt','Sneaker','Bag','Ankle boot']
    sample=st.selectbox('Test example',range(10),format_func=lambda i:labels[i])
    file=st.file_uploader('Optional: use a centred square grayscale image instead',type=['jpg','jpeg','png'])
    if file:
        im=Image.open(file)
        if im.width*im.height>12000000:
            st.warning('Use an image under 12 megapixels.')
            st.stop()
        im=ImageOps.pad(im.convert('L'),(28,28),color=0)
        if st.checkbox('Invert light background'):
            im=ImageOps.invert(im)
        image=np.asarray(im)
    else:
        image=np.load(root/'examples.npz')[ds][sample]
    st.image(image,width=155)
    rows=[]
    for m in ['Naive','EWC','LwF','ER_50','ER_100','ER_200','ER_500','ER_1000']:
        prob=scores(image,root/'models'/f'{ds}_{arch}_{m}.npz')
        rows.append(dict(Strategy=m,Prediction=labels[prob.argmax()],Score=f'{prob.max():.2%}'))
    st.table(pd.DataFrame(rows))
    st.caption('Softmax scores can be overconfident. Illustrative predictions on individual examples do not measure overall accuracy.')
    st.download_button('Download test results',data=(root/'results'/'test_runs.csv').read_bytes(),file_name='test_runs.csv')
