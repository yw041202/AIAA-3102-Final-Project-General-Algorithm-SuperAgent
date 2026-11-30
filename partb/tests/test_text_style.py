import tempfile
import unittest
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import sparse
from partb import DataSplit, Preprocessor
from partb.text_style import style_matrix


class StyleTests(unittest.TestCase):
    def setUp(self):
        self.frame = pd.DataFrame({'A':['WOW 12?!','quiet park'], 'B':['quiet park','New Park 3']})
        self.train = DataSplit('train',self.frame,np.array([0,1]),np.array(['a','b']))

    def processor(self, **options):
        return Preprocessor('text',{'style_features':True,**options}).fit(self.train)

    def test_raw_definitions_and_empty(self):
        values=style_matrix(['WOW 12?!','','你好？！'])
        np.testing.assert_allclose(values[0],[8,2,3.5,1,1,2,.25,1])
        np.testing.assert_array_equal(values[1],np.zeros(8))
        self.assertEqual(values[2,3],1)
        self.assertEqual(values[2,4],1)
        self.assertEqual(values[2,7],0)

    def test_tfidf_unchanged_prefix_and_default(self):
        default=Preprocessor('text').fit(self.train).transform(self.frame)
        disabled=Preprocessor('text',{'style_features':False}).fit(self.train).transform(self.frame)
        enhanced=self.processor().transform(self.frame)
        self.assertEqual((default!=disabled).nnz,0)
        self.assertEqual((default!=enhanced[:,:default.shape[1]]).nnz,0)
        self.assertEqual(enhanced.shape[1],default.shape[1]+16)
        self.assertTrue(sparse.isspmatrix_csr(enhanced))
        self.assertEqual(enhanced.dtype,np.float32)

    def test_difference_reverses_entire_vector(self):
        p=self.processor(combine='difference')
        swapped=self.frame[['B','A']].copy();swapped.columns=['A','B']
        self.assertEqual((p.transform(self.frame)+p.transform(swapped)).nnz,0)
        self.assertEqual(len(p.style_scale),8)

    def test_transform_does_not_fit_or_clip(self):
        p=self.processor(); before=p.style_scale.copy(); vocab=p.transformer.vocabulary_.copy()
        out=p.transform(pd.DataFrame({'A':['NEW '*100], 'B':['unseen']}))
        np.testing.assert_array_equal(before,p.style_scale)
        self.assertEqual(vocab,p.transformer.vocabulary_)
        self.assertGreater(out[0,-16],1)

    def test_save_load_and_old_artifact(self):
        p=self.processor()
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/'p.joblib';p.save(path)
            self.assertEqual((p.transform(self.frame)!=Preprocessor.load(path).transform(self.frame)).nnz,0)
            old=Preprocessor('text').fit(self.train);del old.style_enabled
            old.save(path);self.assertEqual(Preprocessor.load(path).transform(self.frame).shape[0],2)

    def test_explicit_boolean_and_train_only(self):
        for value in ['yes',1,None,[]]:
            with self.assertRaises(ValueError): self.processor(style_features=value)
        val=DataSplit('val',self.frame,None,np.array(['v1','v2']))
        with self.assertRaises(ValueError): Preprocessor('text',{'style_features':True}).fit(val)

    def test_character_and_missing_input(self):
        p=self.processor(analyzer='char')
        result=p.transform(pd.DataFrame({'A':[None],'B':['']}))
        self.assertTrue(np.isfinite(result.data).all())
        self.assertEqual(result[:,-16:].nnz,0)
