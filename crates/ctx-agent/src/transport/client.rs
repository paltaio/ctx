//! The client side of a listener, for one request at a time.

use std::io::BufReader;
use std::net::{SocketAddr, TcpStream};
use std::time::Duration;

use super::Timeouts;
use super::conn::{Input, Output, Sockets, sockets};
use super::dial::{DialError, ask_upgrade};
use super::ws::{self, Endpoint, FrameReader, Message, Opcode, ReadError};
use crate::protocol::{Frame, ReqFrame, Request, ResFrame};

pub struct Client {
    frames: FrameReader<BufReader<Input>>,
    output: Output,
    /// Requests sent; each one's number is its id.
    sent: u32,
}

impl Client {
    /// Connects within `connect` and asks for the upgrade. Every answer,
    /// the upgrade's included, must arrive within `answers` of the
    /// connect; a message over `max_message` bytes is refused.
    pub fn open(
        addr: SocketAddr,
        connect: Duration,
        answers: Duration,
        max_message: u64,
    ) -> Result<Self, DialError> {
        let stream = TcpStream::connect_timeout(&addr, connect).map_err(DialError::Connect)?;
        let timeouts = Timeouts {
            hello: answers,
            silence: answers,
            ..Timeouts::default()
        };
        let Sockets { input, output, .. } = sockets(stream, timeouts).map_err(DialError::Io)?;
        let mut output = Output::Plain(output);
        let host = addr.to_string();
        let input = ask_upgrade(Input::Plain(input), &mut output, &host, "/ws", &[])?;
        Ok(Self {
            frames: FrameReader::new(input, Endpoint::Client, max_message),
            output,
            sent: 0,
        })
    }

    /// Sends a request and waits for its response, or for an error the
    /// server ties to no request. After an error the server may have
    /// handled the request.
    pub fn request(&mut self, request: &Request) -> Result<ResFrame, ReadError> {
        self.sent += 1;
        let id = self.sent.to_string();
        let frame = ReqFrame::new(id.as_str(), request)
            .and_then(|req| serde_json::to_vec(&Frame::Req(req)))
            .map_err(std::io::Error::from)?;
        ws::write_frame(&mut self.output, Endpoint::Client, Opcode::Text, &frame)?;
        loop {
            match self.frames.read_message()? {
                Message::Text(text) => match serde_json::from_str(&text) {
                    Ok(Frame::Res(res)) if res.id == id || res.id.is_empty() => return Ok(res),
                    _ => {}
                },
                Message::Close(_) => {
                    return Err(std::io::Error::from(std::io::ErrorKind::ConnectionReset).into());
                }
                Message::Ping(payload) => {
                    ws::write_frame(&mut self.output, Endpoint::Client, Opcode::Pong, &payload)?;
                }
                Message::Pong(_) | Message::Fragment => {}
            }
        }
    }
}
