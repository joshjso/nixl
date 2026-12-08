/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

// Regression test: a failed WRITE must not leave its notification held on the target.
//
// postXfer() tells the target how many writes to wait for before it releases the notification.
// When one of those writes fails, the target has to learn that it will never arrive:
// the initiator sends it a transfer-error message with the number of writes that did arrive
// (over the self-connection for the same agent), once the transfer's last request has resolved.
// Without a progress thread, the caller's checkXfer() can report the error before every request
// has resolved, and the caller may never call checkXfer() again; the message must still go out
// as the engine is progressed by other calls (here getNotifs()).
//
// A write is made to fail by targeting the half of the destination buffer that is not
// registered: the key is valid, the address is outside its registration, and the EFA device
// completes the write with an error. shm is turned off for this, because shm copies within a
// host without checking the registration's bounds. Where the write still succeeds (another
// provider), there is nothing to check and the test exits 77 (skipped). Every case runs with
// and without a progress thread.

#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "libfabric_backend.h"
#include "test_utils.h"

using namespace std;
using namespace std::chrono;

static const seconds kMaxWait(10);
static const size_t kLen = 4 << 20;

static nixlLibfabricEngine *
createEngine(const string &name, bool progress_thread) {
    nixlBackendInitParams init;
    nixl_b_params_t custom_params;

    init.enableProgTh = progress_thread;
    init.pthrDelay = 100;
    init.localAgent = name;
    init.customParams = &custom_params;
    init.type = "LIBFABRIC";

    auto *engine = new nixlLibfabricEngine(&init);
    nixl_exit_on_failure(!engine->getInitErr(), "Failed to initialize engine " + name);
    return engine;
}

static bool
hasNotif(const notif_list_t &notifs, const string &agent, const string &notif) {
    for (const auto &[from, msg] : notifs) {
        if (from == agent && msg == notif) {
            return true;
        }
    }
    return false;
}

// The destination is registered at half its size; writes target the unregistered upper half.
struct Buffers {
    vector<uint8_t> src = vector<uint8_t>(kLen, 0x5a);
    vector<uint8_t> dst = vector<uint8_t>(2 * kLen, 0);
    nixlBackendMD *src_md = nullptr, *dst_md = nullptr;

    void
    registerOn(nixlLibfabricEngine *initiator, nixlLibfabricEngine *target) {
        nixlBlobDesc src_desc(reinterpret_cast<uintptr_t>(src.data()), kLen, 0, nixl_blob_t());
        nixlBlobDesc dst_desc(reinterpret_cast<uintptr_t>(dst.data()), kLen, 0, nixl_blob_t());
        nixl_exit_on_failure(initiator->registerMem(src_desc, DRAM_SEG, src_md) == NIXL_SUCCESS,
                             "registerMem src failed");
        nixl_exit_on_failure(target->registerMem(dst_desc, DRAM_SEG, dst_md) == NIXL_SUCCESS,
                             "registerMem dst failed");
    }
};

// Posts the failing WRITE and polls checkXfer() only until its first answer that is not
// IN_PROG, as a caller that gives up on an error would. Returns that status.
static nixl_status_t
postFailingWrite(nixlLibfabricEngine *initiator,
                 const string &target_agent,
                 Buffers &bufs,
                 nixlBackendMD *dst_remote,
                 const string &notif,
                 nixlBackendReqH *&handle) {
    nixl_meta_dlist_t local(DRAM_SEG), remote(DRAM_SEG);
    local.addDesc(nixlMetaDesc(reinterpret_cast<uintptr_t>(bufs.src.data()), kLen, 0, bufs.src_md));
    remote.addDesc(
        nixlMetaDesc(reinterpret_cast<uintptr_t>(bufs.dst.data()) + kLen, kLen, 0, dst_remote));
    nixl_opt_b_args_t opt;
    opt.hasNotif = true;
    opt.notifMsg = notif;

    nixl_exit_on_failure(
        initiator->prepXfer(NIXL_WRITE, local, remote, target_agent, handle, &opt) == NIXL_SUCCESS,
        "prepXfer failed");
    nixl_status_t status =
        initiator->postXfer(NIXL_WRITE, local, remote, target_agent, handle, &opt);
    const auto t0 = steady_clock::now();
    while (status == NIXL_IN_PROG && steady_clock::now() - t0 < kMaxWait) {
        status = initiator->checkXfer(handle);
    }
    nixl_exit_on_failure(status != NIXL_IN_PROG,
                         "the write did not resolve within " + to_string(kMaxWait.count()) + " s");
    return status;
}

static void
printSkip(const string &test_case) {
    cout << "libfabric_failed_write_notif_test SKIP [" << test_case
         << "]: the write outside the destination's registration completed successfully on this "
            "provider"
         << endl;
}

// Same agent: initiator and target are one engine. Returns false if the write did not fail.
static bool
sameAgentCase(bool progress_thread) {
    const string test_case =
        string("same agent, ") + (progress_thread ? "progress thread" : "no progress thread");
    const string self = progress_thread ? "SelfPT" : "SelfNoPT";
    const string notif = "notif after a failed same-agent write";
    auto *engine = createEngine(self, progress_thread);

    Buffers bufs;
    bufs.registerOn(engine, engine);
    nixlBackendMD *dst_remote = nullptr;
    nixl_exit_on_failure(engine->loadLocalMD(bufs.dst_md, dst_remote) == NIXL_SUCCESS,
                         "loadLocalMD dst failed");

    nixlBackendReqH *handle = nullptr;
    const nixl_status_t status = postFailingWrite(engine, self, bufs, dst_remote, notif, handle);
    const bool exercised = status != NIXL_SUCCESS;
    if (!exercised) {
        printSkip(test_case);
    } else {
        cout << "libfabric_failed_write_notif_test [" << test_case << "]: write failed with status "
             << status << " as intended" << endl;
        bool got = false;
        const auto t0 = steady_clock::now();
        while (!got && steady_clock::now() - t0 < kMaxWait) {
            notif_list_t notifs;
            engine->getNotifs(notifs);
            got = hasNotif(notifs, self, notif);
            if (!got) {
                this_thread::sleep_for(microseconds(100));
            }
        }
        nixl_exit_on_failure(got, test_case + ": the notification was never released");
        cout << "libfabric_failed_write_notif_test OK [" << test_case
             << "]: notification released after the write failed" << endl;
    }

    nixl_exit_on_failure(engine->releaseReqH(handle) == NIXL_SUCCESS, "releaseReqH failed");
    engine->unloadMD(dst_remote);
    engine->deregisterMem(bufs.dst_md);
    engine->deregisterMem(bufs.src_md);
    delete engine;
    return exercised;
}

// Remote agent: initiator A writes to target B. B is polled on its own thread (it also answers
// A's connection handshake); after the first error, A only calls getNotifs(). Returns false if
// the write did not fail.
static bool
remoteAgentCase(bool progress_thread) {
    const string test_case =
        string("remote agent, ") + (progress_thread ? "progress thread" : "no progress thread");
    const string name_a = progress_thread ? "InitiatorPT" : "InitiatorNoPT";
    const string name_b = progress_thread ? "TargetPT" : "TargetNoPT";
    const string notif = "notif after a failed remote write";
    auto *a = createEngine(name_a, progress_thread);
    auto *b = createEngine(name_b, progress_thread);

    string conn_a, conn_b;
    nixl_exit_on_failure(a->getConnInfo(conn_a) == NIXL_SUCCESS, "getConnInfo(A) failed");
    nixl_exit_on_failure(b->getConnInfo(conn_b) == NIXL_SUCCESS, "getConnInfo(B) failed");
    nixl_exit_on_failure(a->loadRemoteConnInfo(name_b, conn_b) == NIXL_SUCCESS,
                         "loadRemoteConnInfo(A, B) failed");
    nixl_exit_on_failure(b->loadRemoteConnInfo(name_a, conn_a) == NIXL_SUCCESS,
                         "loadRemoteConnInfo(B, A) failed");

    // B's poller: progresses B (without a progress thread nothing else does) and collects its
    // notifications.
    atomic<bool> stop_b{false}, b_got{false};
    thread poll_b([&] {
        while (!stop_b.load()) {
            notif_list_t notifs;
            b->getNotifs(notifs);
            if (hasNotif(notifs, name_a, notif)) {
                b_got = true;
            }
            this_thread::sleep_for(microseconds(100));
        }
    });

    nixl_exit_on_failure(a->connect(name_b) == NIXL_SUCCESS, "connect(A -> B) failed");

    Buffers bufs;
    bufs.registerOn(a, b);
    string dst_public;
    nixl_exit_on_failure(b->getPublicData(bufs.dst_md, dst_public) == NIXL_SUCCESS,
                         "getPublicData dst failed");
    nixlBackendMD *dst_remote = nullptr;
    nixlBlobDesc dst_blob(reinterpret_cast<uintptr_t>(bufs.dst.data()), kLen, 0, dst_public);
    nixl_exit_on_failure(a->loadRemoteMD(dst_blob, DRAM_SEG, name_b, dst_remote) == NIXL_SUCCESS,
                         "loadRemoteMD dst failed");

    nixlBackendReqH *handle = nullptr;
    const nixl_status_t status = postFailingWrite(a, name_b, bufs, dst_remote, notif, handle);
    const bool exercised = status != NIXL_SUCCESS;
    if (!exercised) {
        printSkip(test_case);
    } else {
        cout << "libfabric_failed_write_notif_test [" << test_case << "]: write failed with status "
             << status << " as intended" << endl;
        // A gives up on this transfer: no more checkXfer(), only other calls into the engine.
        const auto t0 = steady_clock::now();
        while (!b_got.load() && steady_clock::now() - t0 < kMaxWait) {
            notif_list_t notifs;
            a->getNotifs(notifs);
            this_thread::sleep_for(microseconds(100));
        }
        nixl_exit_on_failure(b_got.load(),
                             test_case + ": the target never released the notification");
        cout << "libfabric_failed_write_notif_test OK [" << test_case
             << "]: target released the notification after the write failed" << endl;
    }

    nixl_exit_on_failure(a->releaseReqH(handle) == NIXL_SUCCESS, "releaseReqH failed");
    a->unloadMD(dst_remote);
    stop_b = true;
    poll_b.join();
    b->deregisterMem(bufs.dst_md);
    a->deregisterMem(bufs.src_md);
    a->disconnect(name_b);
    b->disconnect(name_a);
    delete a;
    delete b;
    return exercised;
}

int
main() {
    // Before the first engine reads the libfabric environment: see the header comment.
    setenv("FI_EFA_ENABLE_SHM_TRANSFER", "0", 1);
    int exercised = 0;
    for (const bool progress_thread : {true, false}) {
        exercised += sameAgentCase(progress_thread) ? 1 : 0;
        exercised += remoteAgentCase(progress_thread) ? 1 : 0;
    }
    if (exercised == 0) {
        cout << "libfabric_failed_write_notif_test SKIP: no write failed on this host" << endl;
        return 77; // meson: skipped
    }
    return 0;
}
