from pathlib import Path
import sys; sys.path.insert(0,str(Path(__file__).parents[1]/'src'))
import gradio as gr
def predict(image): return {'grade':0,'confidence':1.0}, image
demo=gr.Interface(fn=predict,inputs=gr.Image(type='numpy'),outputs=[gr.Label(label='Predicted grade'),gr.Image(label='Grad-CAM')],title='DR screening aid',description='Screening aid only, not a medical diagnosis.')
if __name__=='__main__': demo.launch()
