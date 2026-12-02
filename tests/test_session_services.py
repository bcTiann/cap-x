"""Interactive auxiliary processes have scoped ownership and cancellation."""

import asyncio
from unittest import IsolatedAsyncioTestCase, TestCase

from capx.web.session_services import SessionServices, ServiceStartupError, _matches_contract


SAM3 = {"_target_": "capx.serving.launch_sam3_server.main", "device": "cpu", "port": 8114}
PYROKI = {"_target_": "capx.serving.launch_pyroki_server.main", "port": 8116}


class Process:
    def __init__(self, port, endpoints):
        self.port = port
        self.endpoints = endpoints
        self.exitcode = None
        self.terminations = 0
        self.closed = False

    def is_alive(self):
        return self.exitcode is None

    def terminate(self):
        self.terminations += 1
        self.exitcode = -15
        self.endpoints.pop(self.port, None)

    def kill(self):
        raise AssertionError("A normally stopping process must not be killed.")

    def join(self, timeout=None):
        pass

    def close(self):
        self.closed = True


class ServicesTest(IsolatedAsyncioTestCase):
    def setUp(self):
        self.endpoints = {}
        self.processes = []
        self.launches = asyncio.Event()
        self.services = SessionServices(launch=self.launch, probe=self.probe, ready_timeout=1)
        self.addAsyncCleanup(self.services.close)
        self.publish_ready = True

    def launch(self, config):
        port = config["port"]
        process = Process(port, self.endpoints)
        self.processes.append(process)
        if self.publish_ready:
            self.endpoints[port] = "ready"
        self.launches.set()
        return process

    def probe(self, service):
        return self.endpoints.get(service.port, "missing")

    async def test_external_service_is_never_owned_or_stopped(self):
        self.endpoints[8114] = "ready"
        async with self.services.acquire([SAM3]):
            self.assertEqual(self.processes, [])
        await self.services.close()
        self.assertEqual(self.endpoints, {8114: "ready"})

    async def test_shared_process_lives_until_last_session_releases(self):
        self.publish_ready = False
        entered = asyncio.Event()
        release = asyncio.Event()

        async def session():
            async with self.services.acquire([SAM3]):
                entered.set()
                await release.wait()

        first = asyncio.create_task(session())
        await self.launches.wait()
        second = asyncio.create_task(session())
        await asyncio.sleep(0)
        self.endpoints[8114] = "ready"
        await entered.wait()
        self.assertEqual(len(self.processes), 1)
        first.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await first
        self.assertTrue(self.processes[0].is_alive())
        release.set()
        await second
        self.assertEqual(self.processes[0].terminations, 1)
        self.assertTrue(self.processes[0].closed)

    async def test_partial_startup_and_unrelated_listener(self):
        self.endpoints[8116] = "occupied"
        with self.assertRaisesRegex(ServiceStartupError, "without a compatible API"):
            async with self.services.acquire([SAM3, PYROKI]):
                self.fail("An incompatible listener cannot be reused.")
        self.assertEqual(self.endpoints, {8116: "occupied"})
        self.assertEqual([process.terminations for process in self.processes], [1])

    async def test_last_startup_cancellation_disposes_process(self):
        self.publish_ready = False
        cancelled = asyncio.Event()

        async def session():
            async with self.services.acquire([SAM3], cancel_event=cancelled):
                self.fail("Cancelled readiness cannot admit the session.")

        task = asyncio.create_task(session())
        await self.launches.wait()
        cancelled.set()
        with self.assertRaises(asyncio.CancelledError):
            await task
        self.assertEqual([process.terminations for process in self.processes], [1])

    async def test_conflicting_yaml_cannot_replace_an_owned_service(self):
        async with self.services.acquire([SAM3]):
            with self.assertRaisesRegex(ServiceStartupError, "different configuration"):
                async with self.services.acquire([SAM3 | {"device": "cuda"}]):
                    self.fail("A different launch configuration cannot share the lease.")
            self.assertTrue(self.processes[0].is_alive())
        self.assertFalse(self.processes[0].is_alive())

    async def test_unready_owned_process_is_cleaned_up_on_timeout(self):
        self.publish_ready = False
        self.services._ready_timeout = 0.03
        with self.assertRaisesRegex(ServiceStartupError, "did not become ready"):
            async with self.services.acquire([SAM3]):
                self.fail("Waiting on an unresponsive service should fail.")
        self.assertFalse(self.processes[0].is_alive())

    async def test_shutdown_drains_incomplete_sessions_and_is_idempotent(self):
        lease = self.services.acquire([SAM3])
        await lease.__aenter__()
        await self.services.close()
        await lease.__aexit__(None, None, None)
        await self.services.close()
        self.assertEqual(self.processes[0].terminations, 1)
        with self.assertRaisesRegex(RuntimeError, "services are closed"):
            async with self.services.acquire([SAM3]):
                self.fail("A closed manager cannot launch services.")


class ContractTest(TestCase):
    def test_identifies_sam3_even_when_sam2_has_the_same_endpoints(self):
        schema = {"$ref": "#/components/schemas/SegmentRequest"}
        document = {
            "paths": {"/segment": {"post": {"requestBody": {"content": {"application/json": {"schema": schema}}}}}},
            "components": {"schemas": {"SegmentRequest": {"properties": {"image_base64": {}, "text_prompt": {}}}}},
        }
        self.assertTrue(_matches_contract(document, ("/segment", {"image_base64", "text_prompt"})))
        self.assertFalse(_matches_contract(document, ("/segment", {"image_base64", "box"})))
        self.assertFalse(_matches_contract(document, ("/detect", {"image_base64"})))
