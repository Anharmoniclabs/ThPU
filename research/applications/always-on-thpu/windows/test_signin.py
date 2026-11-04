import unittest
from verify_signin import eligible

class SigninTests(unittest.TestCase):
    def test_requires_new_logon_and_pending_request(self):
        request={'state':'pending','armed_logon':[1,2]}
        self.assertFalse(eligible(request,[1,2]))
        self.assertTrue(eligible(request,[1,3]))
        for completed in ('passed','failed'):
            self.assertFalse(eligible(dict(request,state=completed),[1,3]))

if __name__=='__main__': unittest.main()
