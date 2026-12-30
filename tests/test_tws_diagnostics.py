import ast
import asyncio
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import AsyncMock, MagicMock

from app.services.tws_diagnostics import redact_tws_logs, tws_exit_message, tws_open_dialog, tws_phase, tws_session_elsewhere


class TwsDiagnosticsTests(unittest.TestCase):
    def test_latest_login_event_wins(self):
        logs = {'ibc': 'Second Factor Authentication initiated\nLogin has completed'}
        self.assertEqual(tws_phase('awaiting_auth', 'running', logs)[0], 'api')
        logs['ibc'] += '\nSecond Factor Authentication initiated'
        self.assertEqual(tws_phase('awaiting_auth', 'running', logs)[0], 'two_factor')

    def test_setting_name_is_not_a_two_factor_event(self):
        logs = {'launcher': 'SecondFactorAuthenticationTimeout=180'}
        self.assertEqual(tws_phase('awaiting_auth', 'running', logs)[0], 'login')

    def test_timeout_and_terminal_states(self):
        logs = {'ibc': 'Second Factor Authentication initiated\nRe-login after second factor authentication timeout not required'}
        self.assertEqual(tws_phase('awaiting_auth', 'running', logs)[0], 'login')
        self.assertEqual(tws_phase('connected', 'running', logs)[0], 'connected')
        self.assertEqual(tws_phase('connected', 'exited', logs)[0], 'error')
        self.assertEqual(tws_phase('error', 'running', logs)[0], 'error')
        self.assertEqual(tws_phase('awaiting_auth', 'running', logs, api_ready=True)[0], 'gateway')

    def test_redacts_actual_runtime_credentials_and_labels(self):
        text = 'new-secret old-secret user-demo\nIbPassword=other-secret\n--pw = hidden\nAuthorization: Bearer abc.def'
        cleaned = redact_tws_logs(text, {'password': 'new-secret', 'username': 'user-demo'}, ['TWS_PASSWORD=old-secret'])
        for secret in ('new-secret', 'old-secret', 'user-demo', 'other-secret', 'hidden', 'abc.def'):
            self.assertNotIn(secret, cleaned)

    UNSUPPORTED_LOG = (
        '2026-12-17 08:00:01:100 IBC: detected dialog entitled: ** no title **; event=Opened\n'
        '2026-12-17 08:00:01:101 IBC: Window structure for dialog entitled: ** no title **; event=Opened\n'
        '\n'
        'null(javax.swing.JRootPane){Object.Component.Container.JComponent.JRootPane}\n'
        '|   null(javax.swing.JLabel){JLabel: <html>The version of the application you are running, 1045.1j, is no longer supported.<br>\n'
        'Please download the current version from our web site.</html>}\n'
        '|   null(javax.swing.JButton){JButton: OK}\n'
        '\n'
    )

    def test_unsupported_version_dialog_is_an_error_with_the_version(self):
        logs = {'ibc': 'Second Factor Authentication initiated\n' + self.UNSUPPORTED_LOG}
        dialog = tws_open_dialog(logs)
        self.assertEqual(dialog['kind'], 'unsupported_version')
        self.assertNotIn('<', dialog['text'])
        for status in ('awaiting_auth', 'error', 'disconnected'):
            phase, message = tws_phase(status, 'running', logs)
            self.assertEqual(phase, 'error')
            self.assertIn('1045.1j', message)
        self.assertEqual(tws_phase('connected', 'running', logs)[0], 'connected')

    def test_closed_or_superseded_dialog_is_ignored(self):
        closed = self.UNSUPPORTED_LOG + '2026-12-17 08:00:09:000 IBC: detected dialog entitled: ** no title **; event=Closed\n'
        self.assertIsNone(tws_open_dialog({'ibc': closed}))
        self.assertIsNone(tws_open_dialog({'ibc': self.UNSUPPORTED_LOG + '2026-12-17 08:01:00:000 IBC: Login has completed\n'}))
        self.assertEqual(tws_phase('awaiting_auth', 'running', {'ibc': closed})[0], 'login')

    def test_exited_gateway_reports_the_dialog_that_was_closed(self):
        closed = self.UNSUPPORTED_LOG + '2026-12-17 08:00:09:000 IBC: detected dialog entitled: ** no title **; event=Closed\n'
        self.assertIn('1045.1j', tws_exit_message({'launcher': closed}))
        self.assertIn('Riprova', tws_exit_message({}))

    def test_informative_dialog_after_login_is_not_reported(self):
        log = (
            '2026-12-17 15:15:05:906 IBC: Login has completed\n'
            '2026-12-17 15:15:10:692 IBC: detected dialog entitled: Login Messages; event=Opened\n'
            '2026-12-17 15:15:10:692 IBC: Window structure for dialog entitled: Login Messages; event=Opened\n'
            '|   |   |   null(javax.swing.JLabel){JLabel: Login Messages}\n'
            '|   |   |   Close(jtscomponents.plaf.dq){JButton: }\n'
        )
        self.assertIsNone(tws_open_dialog({'ibc': log}))
        self.assertEqual(tws_phase('awaiting_auth', 'running', {'ibc': log})[0], 'api')

    def test_other_dialog_text_reaches_the_user_while_waiting(self):
        log = (
            '2026-12-17 08:00:01:101 IBC: Window structure for dialog entitled: IBKR Gateway; event=Opened\n'
            '\n'
            'null(javax.swing.JOptionPane){JOptionPane: Please confirm the change}\n'
            '|   null(javax.swing.JButton){JButton: OK}\n'
            '\n'
            '2026-12-17 08:00:02:000 IBC: detected frame entitled: IBKR Gateway; event=Activated\n'
        )
        phase, message = tws_phase('awaiting_auth', 'running', {'ibc': log})
        self.assertEqual(phase, 'login')
        self.assertIn('Please confirm the change', message)
        self.assertEqual(tws_phase('awaiting_auth', 'running', {'ibc': log}, api_ready=True)[0], 'login')
        frame = log.replace('for dialog entitled', 'for frame entitled')
        self.assertIsNone(tws_open_dialog({'ibc': frame}))

    # Righe del log IBC del 30/12/2026, quando l'app IBKR ha aperto una sessione
    # con lo stesso utente del gateway.
    SESSION_ELSEWHERE_LOG = (
        '2026-12-30 20:48:54:000 IBC: Login has completed\n'
        '2026-12-30 21:03:52:003 IBC: detected frame entitled: Connecting to server...; event=Focused\n'
        '2026-12-30 21:03:52:318 IBC: detected dialog entitled: Existing session detected; event=Opened\n'
        '2026-12-30 21:03:52:319 IBC: User must choose whether to continue with this session (scenario 1)\n'
        '2026-12-30 21:03:52:327 IBC: detected frame entitled: Attempt 2: Authenticating...; event=Lost focus\n'
        '2026-12-30 21:03:52:327 IBC: detected dialog entitled: Existing session detected; event=Activated\n'
        '2026-12-30 21:03:52:328 IBC: detected dialog entitled: Existing session detected; event=Focused\n'
    )

    def test_session_opened_elsewhere_is_recognised_while_its_dialog_is_open(self):
        self.assertTrue(tws_session_elsewhere({'ibc': self.SESSION_ELSEWHERE_LOG}))
        closed = self.SESSION_ELSEWHERE_LOG + '2026-12-30 21:05:00:000 IBC: detected dialog entitled: Existing session detected; event=Closed\n'
        self.assertFalse(tws_session_elsewhere({'ibc': closed}))
        self.assertFalse(tws_session_elsewhere({'ibc': '2026-12-30 20:48:54:000 IBC: Login has completed\n'}))
        self.assertFalse(tws_session_elsewhere({}))

    def test_disconnected_runtime_is_not_starting(self):
        self.assertEqual(tws_phase('disconnected', 'missing', {})[0], 'stopped')


class TwsStatusTests(unittest.IsolatedAsyncioTestCase):
    async def test_status_is_observer_without_spawn_router_or_api_probe(self):
        source = Path('app/services/connection_manager.py').read_text()
        manager_class = next(node for node in ast.parse(source).body if isinstance(node, ast.ClassDef) and node.name == 'ConnectionManager')
        method = next(node for node in manager_class.body if isinstance(node, ast.AsyncFunctionDef) and node.name == 'tws_auth_status')
        session = MagicMock()
        session.get.return_value = SimpleNamespace(config={}, status='awaiting_auth')
        context = MagicMock()
        context.return_value.__enter__.return_value = session
        logs = {'ibc': 'Second Factor Authentication initiated'}
        namespace = {
            'Any': object, 'asyncio': asyncio, 'get_session_context': context,
            'Connection': object, 'ConnectionStatus': SimpleNamespace(AWAITING_AUTH=SimpleNamespace(value='awaiting_auth'), CONNECTED=SimpleNamespace(value='connected'), ERROR=SimpleNamespace(value='error')),
            'TWS_API_PROBE_CACHE_SECONDS': 8, 'read_tws_logs': lambda *args: logs,
            'tws_phase': tws_phase, 'datetime': datetime, 'timezone': timezone,
        }
        exec(compile(ast.Module(body=[method], type_ignores=[]), '<tws_auth_status>', 'exec'), namespace)
        manager = SimpleNamespace(_get_tws_container=lambda connection_id: SimpleNamespace(status='running'), _tws_api_probe_cache={})
        result = await namespace['tws_auth_status'](manager, 7)
        self.assertEqual(result['phase'], 'two_factor')
        self.assertEqual(result['logs'], {})
        self.assertFalse(result['ready_to_connect'])
        result = await namespace['tws_auth_status'](manager, 7, include_logs=True)
        self.assertEqual(result['logs'], logs)
        session.get.return_value.status = 'connected'
        result = await namespace['tws_auth_status'](manager, 7)
        self.assertTrue(result['authenticated'])
        self.assertTrue(result['ready_to_connect'])
        self.assertEqual(result['phase'], 'connected')

    async def test_status_endpoint_checks_owner_before_reading_logs(self):
        source = Path('app/api/connections.py').read_text()
        method = next(node for node in ast.parse(source).body if isinstance(node, ast.AsyncFunctionDef) and node.name == 'tws_auth_status_endpoint')
        method.decorator_list = []
        method.args.defaults = [ast.Constant(value=None) for _ in method.args.defaults]
        tree = ast.fix_missing_locations(ast.Module(body=[method], type_ignores=[]))

        class NotFoundError(Exception):
            def __init__(self, **kwargs):
                self.status_code = kwargs['status_code']

        manager = SimpleNamespace(tws_auth_status=AsyncMock())
        namespace = {
            'Response': object, 'Session': object, 'User': object,
            'get_connection': lambda *args: None, 'HTTPException': NotFoundError,
            'get_connection_manager': lambda: manager,
        }
        exec(compile(tree, '<tws_auth_status_endpoint>', 'exec'), namespace)
        with self.assertRaises(NotFoundError) as error:
            await namespace['tws_auth_status_endpoint'](7, SimpleNamespace(headers={}), True, MagicMock(), SimpleNamespace(id=99))
        self.assertEqual(error.exception.status_code, 404)
        manager.tws_auth_status.assert_not_awaited()


if __name__ == '__main__':
    unittest.main()